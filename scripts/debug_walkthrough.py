"""Step-through script for the debugger: one brief, one stage per function, in the order the system runs.

Use it with the VS Code launch configs ("Walkthrough: ..."). Put breakpoints where the comments say,
or press F10 / F11 from the first line. Offline by default (no key, no network).

  python3 scripts/debug_walkthrough.py B1            # brief id from data/briefs.json
  python3 scripts/debug_walkthrough.py B2            # vague brief: stops to ask a clarifying question
  python3 scripts/debug_walkthrough.py B1 --semantic # also use embeddings (needs data/embeddings_cache.json or a key)
  LOG_LEVEL=DEBUG python3 scripts/debug_walkthrough.py B1   # print every step as a log line
"""
import json
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from hiresense import log  # noqa: E402
from hiresense.config import Settings  # noqa: E402
from hiresense.service import Service  # noqa: E402

BRIEFS = {b["id"]: b for b in json.load(open(os.path.join(ROOT, "data", "briefs.json")))}
CLARIFY = json.load(open(os.path.join(ROOT, "data", "clarifications.json")))


def make_service(semantic=False):
    s = Settings()
    s.api_key = ""                      # offline: rules parser, deterministic agent
    s.semantic = semantic
    s.db_path = os.path.join(tempfile.mkdtemp(), "debug.db")
    s.profiles_path = os.path.join(ROOT, "data", "profiles.json")
    return Service(s)                   # BREAKPOINT 0: Service.__init__ builds the BM25 index (search.py Index.__init__)


def step1_understand_brief(sv, text):
    # Service.start -> _understand -> parse_brief -> parse_rules (hiresense/brief.py)
    sid = sv.start(text)["session_id"]  # BREAKPOINT 1: also try hiresense/brief.py parse_rules
    view = sv.view(sid)
    return sid, view                    # inspect view["requirements"]: must_haves, preferences, questions


def step2_clarify_if_needed(sv, sid, view, bid):
    if view["status"] == "needs_clarification":
        # Service.clarify appends your answer to the brief and parses it again
        view = sv.clarify(sid, CLARIFY[bid])   # BREAKPOINT 2 (only for vague briefs such as B2)
    return view


def step3_search_by_hand(sv, view):
    # The agent calls exactly this inside Agent._round. Calling it directly lets you inspect BM25 on its own.
    from hiresense.agent import filters_of, skills_of
    must = view["requirements"]["must_haves"]
    terms, filters = skills_of(must), filters_of(must)
    hits = sv.index.search(terms, filters["city"], filters["min_years"], filters["max_years"], k=10)
    return hits                         # BREAKPOINT 3: step into Index.search (search.py), watch scores build up


def step4_assess_one_candidate(sv, view, hits):
    # assess() is the evidence check: quote, recency, classifier. This is where verdicts are made.
    from hiresense.assess import assess
    must = view["requirements"]["must_haves"]
    profile = sv.index.profiles[hits[0]["id"]]
    return assess(profile, must)        # BREAKPOINT 4: step into assess.py skill_verdict, then evidence.py


def step5_run_agent(sv, sid):
    # Service.run -> Agent.run: search, assess, decide next strategy, stop rule. Watch `tried` and `action`.
    return sv.run(sid)                  # BREAKPOINT 5: also Agent._next in hiresense/agent.py


def step6_approve_and_save(sv, sid):
    sv.decide_shortlist(sid, True)      # BREAKPOINT 6: the approval gate (service.py decide_shortlist)
    return sv.save_shortlist(sid)       # save_shortlist raises ApprovalRequired if you skipped the line above


def main():
    log.setup()                         # LOG_LEVEL=DEBUG (set in launch.json) prints every step to the terminal
    bid = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "B1"
    sv = make_service(semantic="--semantic" in sys.argv)
    text = BRIEFS[bid]["text"]
    sid, view = step1_understand_brief(sv, text)
    view = step2_clarify_if_needed(sv, sid, view, bid)
    if view["status"] != "ready":
        print("status:", view["status"], "- stopping here")
        return
    hits = step3_search_by_hand(sv, view)
    verdicts = step4_assess_one_candidate(sv, view, hits)
    result = step5_run_agent(sv, sid)
    print("shortlist:", [r["id"] for r in result["shortlist"]["ranked"]] if "shortlist" in result else result.keys())
    print("trace:")
    for t in sv.traces(sid):
        print("  ", t["seq"], t["action"], "|", t["decision"])
    saved = step6_approve_and_save(sv, sid)
    print("saved:", bool(saved))


if __name__ == "__main__":
    main()
