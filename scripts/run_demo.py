"""Drive every brief through the service the way a recruiter would, offline and
scripted, and write outputs/<brief>.json (final state + full trace).

Shows: clarification (B2), adaptation (strategy changes in traces), scenario
comparison (B4), simulated feedback (B1), approval gates, and failure recovery
(a model that returns garbage, B3). Run: python3 scripts/run_demo.py
"""
import json
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from hiresense import llm as llm_mod  # noqa: E402
from hiresense.config import Settings  # noqa: E402
from hiresense.service import ApprovalRequired, Service  # noqa: E402

BRIEFS = {b["id"]: b for b in json.load(open(os.path.join(ROOT, "data", "briefs.json")))}
CLARIFY = json.load(open(os.path.join(ROOT, "data", "clarifications.json")))
REAL = "--real" in sys.argv  # use the model from .env instead of the offline path
OUT = os.path.join(ROOT, "outputs", "real_llm" if REAL else "")


def service(with_fake_llm=False):
    s = Settings()
    if not REAL:
        s.api_key = "fake-key-for-failure-demo" if with_fake_llm else ""
    s.db_path = os.path.join(tempfile.mkdtemp(), "demo.db")
    s.profiles_path = os.path.join(ROOT, "data", "profiles.json")
    return Service(s)


def dump(bid, sv, sid, extra):
    out = {"brief": BRIEFS[bid], "final": sv.view(sid), "events": extra, "trace": sv.traces(sid)}
    with open(os.path.join(OUT, "%s.json" % bid), "w") as f:
        json.dump(out, f, indent=2)
    print("%s: %s | trace steps %d" % (bid, sv.view(sid)["status"], len(out["trace"])))


def approve_and_save(sv, sid, events):
    try:
        sv.save_shortlist(sid)
    except ApprovalRequired as e:
        events.append({"step": "save_before_approval", "blocked": str(e)})
    sv.decide_shortlist(sid, True)
    events.append({"step": "human_approved", "saved": sv.save_shortlist(sid)})


def main():
    os.makedirs(OUT, exist_ok=True)

    # B1 clear: run, simulated recruiter feedback, approve, save
    sv = service()
    sid = sv.start(BRIEFS["B1"]["text"])["session_id"]
    ev = []
    first = sv.run(sid)["shortlist"]["ranked"]
    ev.append({"step": "first_shortlist", "ids": [r["id"] for r in first]})
    fb = sv.feedback(sid, [{"type": "exclude", "id": first[0]["id"]},
                           {"type": "prefer", "signal": "product_company", "weight": 1.0}])
    ev.append({"step": "recruiter_feedback", "items": "excluded top candidate; prefer product companies",
               "before": fb["before"], "after": fb["after"]})
    approve_and_save(sv, sid, ev)
    dump("B1", sv, sid, ev)

    # B2 vague: clarifying questions, scripted answer, run
    sv = service()
    start = sv.start(BRIEFS["B2"]["text"])
    sid, ev = start["session_id"], [{"step": "questions", "asked": start["requirements"]["questions"]}]
    sv.clarify(sid, CLARIFY["B2"])
    ev.append({"step": "recruiter_answer", "answer": CLARIFY["B2"]})
    sv.run(sid)
    approve_and_save(sv, sid, ev)
    dump("B2", sv, sid, ev)

    # B3 complex: the model returns garbage twice -> recovery to the rules parser
    orig = llm_mod.LLM.chat
    llm_mod.LLM.chat = lambda self, messages, purpose="chat", temperature=0.0: "Sure! Here you go: not json at all"
    try:
        sv = service(with_fake_llm=True)
        sid = sv.start(BRIEFS["B3"]["text"])["session_id"]
    finally:
        llm_mod.LLM.chat = orig
    parsed_by = [t["decision"] for t in sv.traces(sid) if t["action"] == "understand_brief"]
    ev = [{"step": "failure_recovery", "model_output": "malformed (not JSON), retried once, still invalid",
           "recovery": "fell back to deterministic rules parser", "parser_used": parsed_by}]
    sv.run(sid)
    approve_and_save(sv, sid, ev)
    dump("B3", sv, sid, ev)

    # B4 hard-to-fill: strategy changes + two-search scenario comparison
    sv = service()
    sid = sv.start(BRIEFS["B4"]["text"])["session_id"]
    sv.run(sid)
    scen = sv.compare_scenarios(sid, {
        "A_strict": [],
        "B_relax_location_and_seniority": [{"op": "drop_kind", "kind": "city"}, {"op": "set_years", "min": 8}],
        "C_relax_technical_musts": [{"op": "to_preference", "name": "Rust"}, {"op": "to_preference", "name": "PCI-DSS"}]})
    ev = [{"step": "scenario_comparison", "result": scen,
           "trade_off": "A and B find nobody who meets every must-have: B only adds provisional candidates "
                        "worth a screening call. C finds 4 qualified people, but only by treating Rust and "
                        "PCI-DSS as preferences, so each lacks the core skills the brief names. These are "
                        "hypotheticals: changing a must-have for real needs human approval, so nothing was applied."}]
    dump("B4", sv, sid, ev)

    # B5 transferable skills
    sv = service()
    sid = sv.start(BRIEFS["B5"]["text"])["session_id"]
    sv.run(sid)
    ev = [{"step": "interpretation",
           "note": "'Go' is a preference, one of Java/Python/C# satisfies the language must-have, 'stack' skills are preferences"}]
    approve_and_save(sv, sid, ev)
    dump("B5", sv, sid, ev)


if __name__ == "__main__":
    main()
