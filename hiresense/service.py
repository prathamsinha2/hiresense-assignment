"""Core service: the one code path behind both the HTTP API and the MCP server.

Human-control rules live here, in code, not in prompts:
  * a mandatory requirement changes only after explicit approval;
  * a shortlist is saved only after explicit approval;
  * repeated requests with the same idempotency key return the first result.
"""
import copy
import json
import os
import time
import uuid

from . import log
from .agent import Agent, rank_score, rationale, uncertainty
from .brief import parse_brief
from .config import Settings
from .llm import LLM
from .search import Index
from .store import Store


L = log.get(__name__)


class ApprovalRequired(Exception):
    pass


class NotFound(Exception):
    pass


class Service:
    def __init__(self, settings=None, index=None, store=None):
        self.s = settings or Settings()
        self.store = store or Store(self.s.db_path)
        self.index = index or Index.from_file(self.s.profiles_path)
        L.info("service ready: %d profiles, db=%s, llm=%s, semantic_search=%s, max_steps=%d",
               len(self.index.profiles), self.s.db_path,
               ("on (%s)" % self.s.model) if self.s.llm_enabled else "off (rules only)",
               "on" if self.s.semantic else "off", self.s.max_steps)

    # ---- helpers
    def _dense(self):
        """Embedding index, built once on first use and only when SEMANTIC_SEARCH=1. If embeddings are
        unavailable the agent runs on BM25 alone."""
        if not self.s.semantic:
            return None
        if not hasattr(self, "_dense_index"):
            try:
                from .embed import DenseIndex, Embedder
                cache = os.path.join(os.path.dirname(os.path.abspath(self.s.profiles_path)), "embeddings_cache.json")
                self._dense_index = DenseIndex(self.index, Embedder(self.s, cache_path=cache))
                L.info("embedding index built: %d vectors (cache %s)", len(self._dense_index.ids), cache)
            except Exception as e:
                L.warning("embedding index unavailable, using BM25 only: %s: %s", type(e).__name__, e)
                self._dense_index = None
        return self._dense_index

    def _state(self, sid):
        st = self.store.get_state(sid)
        if st is None:
            L.debug("session %s not found", sid)
            raise NotFound("unknown session " + sid)
        return st

    def _llm(self, sid):
        if not self.s.llm_enabled:
            return None

        def tracer(action, inp, out, tokens=0, cost=0.0, seconds=0.0, decision=None):
            self.store.trace(sid, action, inp, out, decision=decision, tokens=tokens, cost=cost, seconds=seconds)
        return LLM(self.s, cache=self.store, tracer=tracer)

    def _idem(self, key, fn):
        if key:
            prev = self.store.idem_get(key)
            if prev is not None:
                L.info("idempotency key %s seen before: returning the first result, nothing re-run", key)
                return prev
        out = fn()
        if key:
            self.store.idem_set(key, out)
        return out

    # ---- HTTP/MCP-facing operations
    def start(self, brief_text, idempotency_key=None):
        def run():
            st = {"brief_text": brief_text, "status": "new", "clarifications": [],
                  "pending_changes": {}, "shortlist": None}
            sid = self.store.new_session(st)
            log.bind(sid=sid)
            L.info("session created, brief is %d chars", len(brief_text))
            L.debug("brief text: %s", log.clip(brief_text))
            self._understand(sid, st)
            return {"session_id": sid, **self.view(sid)}
        return self._idem(idempotency_key, run)

    def _understand(self, sid, st):
        t0 = time.time()
        req, how = parse_brief(st["brief_text"], self._llm(sid))
        st["requirements"] = req
        # Questions are always shown, but only block the run when nothing checkable was understood.
        has_skill = any(m["kind"] == "skill" for m in req["must_haves"])
        st["status"] = "ready" if has_skill else "needs_clarification"
        L.info("brief understood by %s: %d must-haves, %d preferences, %d questions -> status %s",
               how, len(req["must_haves"]), len(req["preferences"]), len(req["questions"]), st["status"])
        L.debug("must-haves: %s", log.clip(req["must_haves"]))
        L.debug("preferences: %s | inferred: %s | unknowns: %s", req["preferences"], req.get("inferred"), req.get("unknowns"))
        if req["questions"]:
            L.debug("clarifying questions: %s", req["questions"])
        if not has_skill:
            L.info("no checkable skill found: run is blocked until the recruiter answers /clarify")
        self.store.set_state(sid, st)
        self.store.trace(sid, "understand_brief", {"chars": len(st["brief_text"])},
                         {"must_haves": len(req["must_haves"]), "questions": len(req["questions"])},
                         decision="parser=" + how + (" (%s)" % req["fallback_reason"] if req.get("fallback_reason") else ""),
                         seconds=time.time() - t0)

    def view(self, sid):
        st = self._state(sid)
        return {"status": st["status"], "requirements": st["requirements"],
                "pending_changes": st["pending_changes"], "shortlist": st["shortlist"]}

    def clarify(self, sid, answer_text, idempotency_key=None):
        def run():
            st = self._state(sid)
            st["clarifications"].append(answer_text)
            L.info("recruiter answered a clarifying question (%d chars); re-parsing the brief", len(answer_text))
            L.debug("answer: %s", log.clip(answer_text))
            st["brief_text"] += "\n" + answer_text
            self.store.trace(sid, "clarify", {"answer": answer_text}, None, decision="human_input")
            self._understand(sid, st)
            return self.view(sid)
        return self._idem(idempotency_key, run)

    def propose_change(self, sid, change):
        """change: {"op": "add_must"|"remove_must"|"add_pref", "item": {...}}.
        Anything touching a must-have is held until a human approves it."""
        st = self._state(sid)
        if change.get("op") in ("add_must", "remove_must"):
            cid = uuid.uuid4().hex[:8]
            st["pending_changes"][cid] = change
            self.store.set_state(sid, st)
            L.info("must-have change %s (%s %s) held for human approval as change_id=%s",
                   change["op"], change.get("item", {}).get("kind"), change.get("item", {}).get("name", ""), cid)
            self.store.trace(sid, "propose_change", change, None, decision="held_for_approval")
            return {"change_id": cid, "status": "pending_approval"}
        if change.get("op") == "add_pref":
            st["requirements"]["preferences"].append(change["item"])
            self.store.set_state(sid, st)
            L.info("preference added at once (no approval needed): %s", change["item"])
            self.store.trace(sid, "propose_change", change, None, decision="applied_preference")
            return {"status": "applied"}
        L.debug("rejected change with unknown op: %s", change)
        raise ValueError("unknown change op")

    def decide_change(self, sid, change_id, approve):
        st = self._state(sid)
        change = st["pending_changes"].pop(change_id, None)
        if change is None:
            raise NotFound("unknown change")
        L.info("change %s %s by a human: %s", change_id, "APPROVED" if approve else "REJECTED", change)
        if approve:
            must = st["requirements"]["must_haves"]
            if change["op"] == "add_must":
                must.append(change["item"])
            else:
                st["requirements"]["must_haves"] = [m for m in must if m != change["item"]]
        self.store.set_state(sid, st)
        self.store.trace(sid, "decide_change", {"change_id": change_id}, None,
                         decision="approved" if approve else "rejected")
        return self.view(sid)

    def set_shortlist(self, sid, shortlist):
        st = self._state(sid)
        st["shortlist"] = shortlist
        st["status"] = "shortlist_ready"
        self.store.set_state(sid, st)
        return self.view(sid)

    def decide_shortlist(self, sid, approve):
        st = self._state(sid)
        if st["status"] != "shortlist_ready":
            L.debug("approve/reject refused: status is %s, not shortlist_ready", st["status"])
            raise ValueError("no shortlist awaiting a decision")
        st["status"] = "approved" if approve else "rejected"
        self.store.set_state(sid, st)
        L.info("shortlist %s by a human (%d candidates)", st["status"].upper(), len((st["shortlist"] or {}).get("ranked", [])))
        self.store.trace(sid, "decide_shortlist", None, None,
                         decision="approved" if approve else "rejected")
        return self.view(sid)

    def traces(self, sid):
        self._state(sid)
        return self.store.get_traces(sid)

    # ---- MCP-facing tools
    def search_profiles(self, terms, city=None, min_years=None, max_years=None, k=20, sid=None):
        res = self.index.search(terms, city, min_years, max_years, k)
        L.info("search_profiles tool: terms=%s city=%s years=%s-%s k=%s -> %d results",
               terms, city, min_years, max_years, k, len(res))
        if sid:
            self.store.trace(sid, "search_profiles",
                             {"terms": terms, "city": city, "min_years": min_years, "max_years": max_years},
                             {"returned": len(res), "top": [r["id"] for r in res[:5]]})
        return res

    def read_profile(self, pid, sid=None):
        p = self.index.profiles.get(pid)
        if p is None:
            raise NotFound("unknown profile " + pid)
        out = copy.deepcopy(p)
        out["_injection_flagged"] = pid in self.index.flagged
        L.info("read_profile tool: %s (injection_flagged=%s)", pid, out["_injection_flagged"])
        if sid:
            self.store.trace(sid, "read_profile", {"id": pid}, {"flagged": out["_injection_flagged"]})
        return out

    def save_shortlist(self, sid):
        st = self._state(sid)
        if st["status"] != "approved":
            L.debug("save refused by the approval gate: status is %s, not approved", st["status"])
            raise ApprovalRequired("shortlist must be approved by a human before saving")
        self.store.save_shortlist(sid, st["shortlist"])
        L.info("shortlist saved after human approval (%d candidates)", len(st["shortlist"].get("ranked", [])))
        st["status"] = "saved"
        self.store.set_state(sid, st)
        self.store.trace(sid, "save_shortlist", None, None, decision="saved_after_approval")
        return {"saved": True}

    # ---- agent run, feedback, scenarios
    def run(self, sid, idempotency_key=None):
        """Run the adaptive agent on the current requirements. Refuses while
        clarifying questions are unanswered or must-have changes are pending."""
        def go():
            st = self._state(sid)
            if st["status"] == "needs_clarification":
                L.debug("run refused: clarifying questions are unanswered")
                raise ValueError("answer the clarifying questions first")
            if st["pending_changes"]:
                L.debug("run refused: pending must-have changes %s", list(st["pending_changes"]))
                raise ValueError("resolve pending must-have changes first")
            t0 = time.time()
            L.info("agent run started: %d must-haves, %d excluded, weights=%s, planner=%s",
                   len(st["requirements"]["must_haves"]), len(st.get("excluded", [])), st.get("weights") or {},
                   "llm" if self.s.llm_enabled else "rules")
            llm = self._llm(sid)
            advisor = self._make_advisor(llm) if llm else None
            agent = Agent(self.index, advisor=advisor, max_steps=self.s.max_steps,
                          dense=self._dense(), query_text=st["brief_text"])

            def emit(action, inp, out, decision=None):
                self.store.trace(sid, action, inp, out, decision=decision)
            res = agent.run(st["requirements"], excluded=st.get("excluded", []),
                            weights=st.get("weights"), emit=emit)
            st["last_run"] = res
            self.store.set_state(sid, st)
            L.info("agent run finished in %.0f ms: %d qualified, %d provisional, %d failed, %d assessed, strategies=%s, shortlist=%s",
                   (time.time() - t0) * 1000, res["qualified_total"], res["provisional_total"], res["excluded_failures"],
                   res["assessed"], res["strategies_tried"], [r["id"] for r in res["shortlist"]])
            self.store.trace(sid, "run_complete", None,
                             {"qualified": res["qualified_total"], "provisional": res["provisional_total"]},
                             decision="shortlist ready for human approval", seconds=time.time() - t0)
            self.set_shortlist(sid, {"ranked": res["shortlist"], "provisional": res["provisional"],
                                     "excluded_failures": res["excluded_failures"],
                                     "excluded_examples": res["excluded_examples"],
                                     "strategies_tried": res["strategies_tried"]})
            return self.view(sid)
        return self._idem(idempotency_key, go)

    @staticmethod
    def _make_advisor(llm):
        """LLM planner: picks the next search strategy from the allowed set and may propose extra search
        words. It sees only counts per requirement and action names, never profile text, so profile
        content cannot steer it. Code validates both the action and every word."""
        info = {"RELAX_FILTERS": "retry without city/years search filters",
                "WIDEN": "add adjacent skills as search terms",
                "REORDER": "search by the rarest must-have skill first",
                "EXPAND_TERMS": "add up to 4 search words you think candidates would use for the weakest requirement"}

        def validate(o):
            if not isinstance(o.get("action"), str):
                raise ValueError("action must be a string")

        def advise(remaining, ctx):
            prompt = ("A recruiting search found %d qualified candidates so far (target 5). Strategies already tried: %s. "
                      "Per requirement, counts of candidates found so far as met / unknown / not_met: %s. "
                      "Choose ONE next strategy from: %s. If you choose EXPAND_TERMS, also give \"terms\": a list of up to 4 short "
                      "search words or phrases. Reply JSON only: {\"action\": \"<name>\", \"terms\": [], \"why\": \"<short>\"}."
                      % (ctx["qualified"], ", ".join(ctx["tried"]) or "none", json.dumps(ctx.get("requirements", {})),
                         "; ".join("%s (%s)" % (r, info[r]) for r in remaining)))
            o = llm.json_chat([{"role": "user", "content": prompt}], validate, purpose="advise_strategy")
            L.debug("planner LLM suggested %s, terms=%s, why=%s", o.get("action"), o.get("terms"), o.get("why"))
            return o["action"], o.get("terms") or []
        return advise

    def feedback(self, sid, items):
        """Simulated recruiter feedback. Re-ranks from the same candidates by
        changing session-level rules (exclusions, signal weights). No model
        weights change: see ENGINEERING_NOTE.md for how this differs from learning."""
        st = self._state(sid)
        before = [r["id"] for r in (st["shortlist"] or {}).get("ranked", [])]
        excluded = set(st.get("excluded", []))
        weights = dict(st.get("weights") or {})
        for it in items:
            if it["type"] == "exclude":
                excluded.add(it["id"])
            elif it["type"] == "prefer":
                weights[it["signal"]] = weights.get(it["signal"], 1.0) + float(it.get("weight", 1.0))
            else:
                L.debug("rejected feedback item with unknown type: %s", it)
                raise ValueError("unknown feedback type")
        st["excluded"], st["weights"] = sorted(excluded), weights
        self.store.set_state(sid, st)
        L.info("recruiter feedback applied: excluded=%s, weights=%s; re-running the agent", st["excluded"], weights)
        self.store.trace(sid, "feedback", items, None, decision="session rules updated")
        self.run(sid)
        after = [r["id"] for r in self._state(sid)["shortlist"]["ranked"]]
        self.store.trace(sid, "feedback_effect", {"before": before}, {"after": after},
                         decision="ranking changed" if before != after else "ranking unchanged")
        L.info("feedback effect: before=%s after=%s", before, after)
        return {"before": before, "after": after, **self.view(sid)}

    def compare_scenarios(self, sid, scenarios):
        """scenarios: {name: [change, ...]} where change = {"op": "drop_must"|"to_preference"|"set_years", ...}.
        Hypothetical only: the session's real requirements are never touched."""
        st = self._state(sid)
        out = {}
        L.info("what-if scenarios on a copy of the requirements: %s", list(scenarios))
        for name, changes in scenarios.items():
            req = copy.deepcopy(st["requirements"])
            L.debug("scenario %s: changes=%s", name, changes)
            for c in changes:
                if c["op"] == "to_preference":
                    moved = [m for m in req["must_haves"] if m.get("name") == c["name"]]
                    req["must_haves"] = [m for m in req["must_haves"] if m not in moved]
                    req["preferences"] += moved
                elif c["op"] == "set_years":
                    for m in req["must_haves"]:
                        if m["kind"] == "years":
                            m["min"], m["max"] = c["min"], c.get("max")
                elif c["op"] == "drop_kind":  # e.g. drop the city requirement for a scenario
                    req["must_haves"] = [m for m in req["must_haves"] if m["kind"] != c["kind"]]
                elif c["op"] == "drop_must":
                    req["must_haves"] = [m for m in req["must_haves"] if m.get("name") != c["name"]]
            res = Agent(self.index, max_steps=self.s.max_steps).run(req)
            L.info("scenario %s: %d qualified, %d provisional", name, res["qualified_total"], res["provisional_total"])
            out[name] = {"changes": changes, "qualified": res["qualified_total"],
                         "provisional": res["provisional_total"],
                         "top": [{"id": r["id"], "rationale": r["rationale"], "gaps": r["uncertainty"]}
                                 for r in res["shortlist"]]}
        self.store.trace(sid, "compare_scenarios", list(scenarios), {k: v["qualified"] for k, v in out.items()},
                         decision="hypothetical only; requirements unchanged")
        return out
