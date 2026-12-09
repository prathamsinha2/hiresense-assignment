"""The adaptive search agent.

The agent chooses its next step from what it observed. Actions come from a
fixed set and code validates each one, so behaviour is adaptive but bounded:
  SEARCH(terms, filters)   find candidates
  RELAX_FILTERS            drop city/years from the SEARCH only (verdicts still enforce them)
  WIDEN                    add adjacent skills as search terms (never as proof)
  REORDER                  search per must-have, rarest skill first
  STOP(reason)

Stopping conditions: enough qualified candidates; no new candidates for two
rounds; every strategy tried; step cap; LLM budget. The default policy is
rule-based and deterministic; an LLM advisor may pick among the allowed
actions and is ignored if it returns anything invalid.
"""
import re

from . import log
from .assess import assess, evidence_is_real, model
from .normalize import ADJACENT
from .embed import rrf
from .search import Index  # noqa: F401  (type reference)

L = log.get(__name__)
TARGET = 5
SERVICES_RX = re.compile(r"services|consulting|outsourc|solutions", re.I)


def skills_of(must_haves):
    out = []
    for m in must_haves:
        if m["kind"] == "skill":
            out += m.get("any_of") or [m["name"]]
    return out


def filters_of(must_haves):
    f = {"city": None, "min_years": None, "max_years": None}
    for m in must_haves:
        if m["kind"] == "city" and len(m["names"]) == 1:
            f["city"] = m["names"][0]
        if m["kind"] == "years":
            f["min_years"], f["max_years"] = m["min"], m.get("max")
    return f


def requirement_stats(seen):
    """Aggregate view of what the search has found, per requirement: counts of met / unknown / not_met.
    This is all the planner is shown: counts and names, never profile text."""
    stats = {}
    for r in seen.values():
        for v in r["verdicts"]:
            req = v["requirement"]
            name = req.get("name") or "/".join(req.get("any_of", [])) or req["kind"]
            s = stats.setdefault(name, {"met": 0, "unknown": 0, "not_met": 0})
            s[v["verdict"]] += 1
    return stats


_TERM_OK = re.compile(r"^[A-Za-z0-9#+.\- ]{2,30}$")


def safe_terms(raw, limit=4):
    """Validate planner-suggested search words. They only widen retrieval; evidence is still judged by code."""
    out = []
    for t in raw if isinstance(raw, list) else []:
        t = str(t).strip()
        if _TERM_OK.match(t) and len(t.split()) <= 3 and t.lower() not in [o.lower() for o in out]:
            out.append(t)
    return out[:limit]


def classify(verdicts):
    vs = [v["verdict"] for v in verdicts]
    if not vs:
        return "provisional"
    if "not_met" in vs:
        return "failed"
    return "qualified" if all(v == "met" for v in vs) else "provisional"


def evidence_strength(p, verdicts):
    """Mean classifier score over the quotes that back skill verdicts (0..1)."""
    scores = []
    for v in verdicts:
        ev = v.get("evidence") or {}
        if v["verdict"] == "met" and "quote" in ev:
            req = v["requirement"]
            sk = req.get("name") or (req.get("any_of") or [""])[0]
            scores.append(model().score(ev["quote"], sk))
    return sum(scores) / len(scores) if scores else 0.0


def is_product_company(p):
    jobs = p.get("jobs") or []
    return bool(jobs) and not any(SERVICES_RX.search(j.get("company", "")) for j in jobs)


def preference_score(p, preferences, weights=None):
    """Job-relevant preference signals only. Returns (score, hits, misses)."""
    weights = weights or {}
    from .assess import skill_verdict
    score, hits, misses = 0.0, [], []
    for pref in preferences:
        if pref["kind"] == "skill":
            v = skill_verdict(p, pref["name"])
            w = weights.get(pref["name"], 1.0)
            if v["verdict"] == "met":
                score += w
                hits.append(pref["name"])
            else:
                misses.append(pref["name"])
        elif pref["kind"] == "product_company":
            w = weights.get("product_company", 1.0)
            if is_product_company(p):
                score += w
                hits.append("product_company")
            else:
                misses.append("product_company")
    for sig, w in weights.items():  # recruiter-added signals not in the brief
        if sig == "product_company" and not any(x["kind"] == "product_company" for x in preferences):
            if is_product_company(p):
                score += w
                hits.append(sig)
    return score, hits, misses


def rank_score(p, verdicts, preferences, weights=None):
    pref, hits, misses = preference_score(p, preferences, weights)
    return round(evidence_strength(p, verdicts) + pref, 4), hits, misses


def uncertainty(p, verdicts, flagged, misses):
    notes = []
    for v in verdicts:
        if v["verdict"] == "unknown":
            notes.append("%s: %s" % (_name(v["requirement"]), v["reason"]))
    if flagged:
        notes.append("profile text contained instruction-like content, which was removed and ignored")
    for m in misses:
        notes.append("preference not evidenced: " + m)
    return notes


def _name(req):
    if req["kind"] == "skill":
        return req.get("name") or "/".join(req.get("any_of", []))
    return req["kind"]


def rationale(p, verdicts, hits):
    parts = []
    for v in verdicts:
        r = v["requirement"]
        parts.append("%s met" % _name(r) if v["verdict"] == "met" else "%s %s" % (_name(r), v["verdict"]))
    s = "; ".join(parts)
    if hits:
        s += ". Also matches preferences: " + ", ".join(hits)
    return s


class Agent:
    def __init__(self, index, advisor=None, max_steps=12, target=TARGET, dense=None, query_text=None):
        self.index = index
        self.dense, self.query_text = dense, query_text  # optional embedding retrieval; BM25 stays the fallback
        self.advisor = advisor
        self.max_steps = max_steps
        self.target = target

    # ---- one search round: retrieve then assess
    def _round(self, must, terms, filters, seen, excluded, use_classifier=True):
        hits = self.index.search(terms, filters.get("city"), filters.get("min_years"),
                                 filters.get("max_years"), k=60, exclude=excluded)
        L.debug("BM25 returned %d hits, top 5: %s", len(hits), [(h["id"], h["score"]) for h in hits[:5]])
        if self.dense and self.query_text:
            hits = self._hybrid(hits, filters, excluded)
        fresh = [h for h in hits if h["id"] not in seen]
        L.debug("%d hits are new (not assessed in an earlier round)", len(fresh))
        for h in fresh:
            p = self.index.profiles[h["id"]]
            v = assess(p, must, use_classifier)
            assert all(evidence_is_real(p, x) for x in v), "fabricated evidence"
            seen[h["id"]] = {"verdicts": v, "bm25": h["score"], "klass": classify(v)}
            if L.isEnabledFor(10):  # DEBUG: one line per candidate, with each requirement's verdict and reason
                L.debug("assessed %s -> %s | %s", h["id"], seen[h["id"]]["klass"],
                        "; ".join("%s=%s (%s)" % (_name(x["requirement"]), x["verdict"], x["reason"]) for x in v))
        return hits, fresh

    def _hybrid(self, bm25_hits, filters, excluded):
        """Merge BM25 candidates with embedding neighbours (reciprocal rank fusion). The embeddings only
        widen who gets assessed; verdicts still need a quoted hands-on sentence, so this cannot invent evidence.
        Any embedding failure falls back to the BM25 list."""
        try:
            idx = self.index
            allowed = {pid for pid in idx.profiles
                       if idx._passes(pid, filters.get("city"), filters.get("min_years"), filters.get("max_years"))}
            dh = self.dense.search(self.query_text, k=60, allowed=allowed, exclude=self._excluded)
            self.hybrid_used = True
            fused = rrf([bm25_hits, dh], top=60)
            only_dense = {h["id"] for h in dh} - {h["id"] for h in bm25_hits}
            L.debug("hybrid: %d profiles pass filters, %d embedding hits, %d found only by embeddings, %d after fusion",
                    len(allowed), len(dh), len(only_dense), len(fused))
            return fused
        except Exception as e:
            self.hybrid_failed = True
            L.warning("hybrid retrieval failed, falling back to BM25: %s: %s", type(e).__name__, e)
            return bm25_hits

    def run(self, requirements, excluded=(), weights=None, use_classifier=True, emit=None):
        emit = emit or (lambda *a, **k: None)
        must, prefs = requirements["must_haves"], requirements["preferences"]
        seen, excluded = {}, set(excluded)
        self._excluded = excluded
        self.hybrid_used = self.hybrid_failed = False
        tried, no_new, step = [], 0, 0
        self._expand = []
        terms = skills_of(must)
        filters = filters_of(must)
        action = ("SEARCH", "initial search on all must-have skills with filters")

        while step < self.max_steps:
            step += 1
            name = action[0]
            if name == "STOP":
                L.info("agent STOP after %d rounds: %s", step - 1, action[1])
                emit("stop", {"reason": action[1]}, None, decision=action[1])
                break
            if name == "RELAX_FILTERS":
                filters = {"city": None, "min_years": None, "max_years": None}
            elif name == "WIDEN":
                extra = [a for s in skills_of(must) for a in ADJACENT.get(s, []) if a not in terms]
                terms = terms + extra
            elif name == "EXPAND_TERMS":
                terms = terms + [t for t in self._expand if t not in terms]
            elif name == "REORDER":
                # rarest skill first: a rare must-have is the best discriminator
                counts = {s: len(self.index.search([s], k=10 ** 6)) for s in skills_of(must)}
                terms = sorted(skills_of(must), key=lambda s: counts[s])
            L.debug("round %d %s: terms=%s filters=%s", step, name, terms, filters)
            hits, fresh = self._round(must, terms, filters, seen, excluded, use_classifier)
            q = sum(1 for r in seen.values() if r["klass"] == "qualified")
            pv = sum(1 for r in seen.values() if r["klass"] == "provisional")
            L.info("round %d %s (%s): retrieved %d, new %d -> qualified %d, provisional %d",
                   step, name, "hybrid" if self.hybrid_used else "bm25", len(hits), len(fresh), q, pv)
            emit(name.lower(), {"terms": terms, "filters": filters,
                                "retrieval": "hybrid" if self.hybrid_used else "bm25"},
                 {"retrieved": len(hits), "new": len(fresh), "qualified": q, "provisional": pv},
                 decision=action[1])
            tried.append(name)
            no_new = no_new + 1 if not fresh else 0
            action = self._next(tried, q, no_new, requirements, requirement_stats(seen))
            L.debug("next action: %s, because %s", action[0], action[1])
        else:
            L.info("agent stopped at the step cap (%d)", self.max_steps)
        return self._finish(seen, prefs, weights, tried, step)

    def _next(self, tried, qualified, no_new, requirements, stats=None):
        if qualified >= self.target:
            return ("STOP", "enough qualified candidates (%d)" % qualified)
        if no_new >= 2:
            return ("STOP", "two rounds with no new candidates")
        order = ["RELAX_FILTERS", "WIDEN", "REORDER"]
        if self.advisor:  # EXPAND_TERMS is only available when a planner can propose the words
            order.append("EXPAND_TERMS")
        remaining = [a for a in order if a not in tried]
        if not remaining:
            return ("STOP", "all strategies tried")
        pick = next(a for a in remaining if a != "EXPAND_TERMS") if any(a != "EXPAND_TERMS" for a in remaining) else remaining[0]
        extra = []
        if self.advisor:
            try:
                s = self.advisor(remaining, {"qualified": qualified, "tried": tried, "requirements": stats or {}})
                action, words = (s if isinstance(s, tuple) else (s, []))
                if action in remaining:  # anything else is ignored
                    if action == "EXPAND_TERMS":
                        extra = safe_terms(words)
                        L.debug("planner words %s -> %s after validation", words, extra)
                        if extra:
                            pick = action
                    else:
                        pick = action
                else:
                    L.warning("planner chose %r, which is not allowed now %s: ignored, using %s", action, remaining, pick)
            except Exception as e:
                L.warning("planner failed (%s: %s): using the rule order, %s", type(e).__name__, e, pick)
        if pick == "EXPAND_TERMS":
            if not extra:  # nothing valid to add; fall back to a strategy that does something
                rest = [a for a in remaining if a != "EXPAND_TERMS"]
                if not rest:
                    return ("STOP", "all strategies tried")
                pick = rest[0]
            else:
                self._expand = extra
        why = {"RELAX_FILTERS": "too few qualified (%d): retry search without city/years filters (verdicts still enforce them)",
               "WIDEN": "too few qualified (%d): add adjacent skills as search terms to reach hidden candidates",
               "REORDER": "too few qualified (%d): search by rarest must-have first",
               "EXPAND_TERMS": "too few qualified (%d): planner added search words " + ", ".join(extra)}[pick] % qualified
        return (pick, why)

    def _finish(self, seen, prefs, weights, tried, steps):
        qualified, provisional, failed = [], [], []
        for pid, r in seen.items():
            p = self.index.profiles[pid]
            flagged = pid in self.index.flagged
            score, hits, misses = rank_score(p, r["verdicts"], prefs, weights)
            row = {"id": pid, "name": p.get("name"), "title": p.get("title"), "score": score,
                   "verdicts": r["verdicts"], "rationale": rationale(p, r["verdicts"], hits),
                   "uncertainty": uncertainty(p, r["verdicts"], flagged, misses),
                   "injection_flagged": flagged}
            {"qualified": qualified, "provisional": provisional, "failed": failed}[r["klass"]].append(row)
        class_by_id = {pid: r["klass"] for pid, r in seen.items()}
        key = lambda x: (-x["score"], x["id"])  # noqa: E731
        qualified.sort(key=key)
        for r in qualified[:self.target]:
            L.debug("ranked %s score=%s (evidence strength + preferences) | %s", r["id"], r["score"], r["rationale"])
        provisional.sort(key=lambda x: (sum(v["verdict"] == "unknown" for v in x["verdicts"]), -x["score"], x["id"]))
        return {"shortlist": qualified[:self.target], "qualified_total": len(qualified),
                "provisional": provisional[:10], "provisional_total": len(provisional),
                "excluded_failures": len(failed),
                "excluded_examples": [{"id": f["id"], "failed": [_name(v["requirement"]) + ": " + v["reason"]
                                       for v in f["verdicts"] if v["verdict"] == "not_met"][:2]} for f in failed[:5]],
                "strategies_tried": tried, "steps": steps, "assessed": len(seen), "class_by_id": class_by_id}
