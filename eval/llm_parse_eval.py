"""Brief understanding: rules parser vs real LLM, scored against the must-haves
written in labels/RUBRIC.md. Needs LLM_API_KEY. Run: python3 eval/llm_parse_eval.py
Writes eval/llm_parse_results.json (calls, tokens, latency measured on this run)."""
import json
import os
import statistics
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from hiresense.brief import parse_brief, parse_rules  # noqa: E402
from hiresense.config import Settings  # noqa: E402
from hiresense.llm import LLM  # noqa: E402
from hiresense.store import Store  # noqa: E402

BRIEFS = {b["id"]: b["text"] for b in json.load(open(os.path.join(ROOT, "data", "briefs.json")))}
CLAR = json.load(open(os.path.join(ROOT, "data", "clarifications.json")))
S = lambda *n: ("skill", frozenset(n))  # noqa: E731
EXPECTED = {  # from labels/RUBRIC.md
    "B1": {S("Java"), S("Kafka"), S("Distributed Systems"), ("years", 5, 8), ("city", frozenset(["Bengaluru"]))},
    "B2+answer": {S("SQL"), S("Python"), ("years", 3, None), ("city", frozenset(["Bengaluru"]))},
    "B3": {S("Python"), S("Kubernetes"), S("Feature Store"), S("Streaming"), ("years", 6, None),
           ("city", frozenset(["Bengaluru", "Pune"])), ("leadership",)},
    "B4": {S("Rust"), S("Kafka"), S("PCI-DSS"), ("years", 10, None), ("city", frozenset(["Bengaluru"])), ("leadership",)},
    "B5": {S("Go", "Java", "C#", "Python"), S("Docker", "Kubernetes"), ("years", 4, None), ("city", frozenset(["Bengaluru"]))},
}
TEXT = dict(BRIEFS, **{"B2+answer": BRIEFS["B2"] + " " + CLAR["B2"]})


def norm(req):
    out = set()
    for m in req["must_haves"]:
        if m["kind"] == "skill":
            out.add(S(*(m.get("any_of") or [m["name"]])))
        elif m["kind"] == "years":
            out.add(("years", m["min"], m.get("max")))
        elif m["kind"] == "city":
            out.add(("city", frozenset(m["names"])))
        elif m["kind"] == "leadership":
            out.add(("leadership",))
    return out


def fmt(items):
    return sorted(str(sorted(i[1])) if i[0] == "skill" else str(i[1:] if i[0] != "city" else sorted(i[1])) + i[0] if False else
                  (i[0] + ":" + (",".join(sorted(i[1])) if i[0] in ("skill", "city") else "/".join(map(str, i[1:])))) for i in items)


def prf(got, want):
    tp = len(got & want)
    p = tp / len(got) if got else 0.0
    r = tp / len(want) if want else 1.0
    return round(p, 3), round(r, 3)


def main():
    s = Settings()
    if not s.llm_enabled:
        sys.exit("set LLM_API_KEY first")
    store = Store(os.path.join(tempfile.mkdtemp(), "c.db"))  # fresh cache: measure real calls
    res = {"model": s.model, "briefs": {}}
    lat = []
    tot = {"calls": 0, "tokens": 0}
    for key, want in EXPECTED.items():
        rules = norm(parse_rules(TEXT[key]))
        llm = LLM(s, cache=store)
        t0 = time.time()
        req, how = parse_brief(TEXT[key], llm)
        dt = time.time() - t0
        lat.append(dt)
        tot["calls"] += llm.calls
        tot["tokens"] += llm.tokens
        got = norm(req)
        res["briefs"][key] = {"rules": dict(zip(("precision", "recall"), prf(rules, want))),
                              "llm": dict(zip(("precision", "recall"), prf(got, want))), "llm_parser_used": how,
                              "llm_seconds": round(dt, 1), "llm_tokens": llm.tokens,
                              "llm_missing": fmt(want - got), "llm_extra": fmt(got - want),
                              "rules_missing": fmt(want - rules), "rules_extra": fmt(rules - want)}
    res["totals"] = {**tot, "median_seconds": round(statistics.median(lat), 1), "max_seconds": round(max(lat), 1),
                     "cost_usd": 0.0, "note": "free tier; cost_usd is 0 by plan, not a measured price"}
    out = os.environ.get("EVAL_OUT", "llm_parse_results.json")
    json.dump(res, open(os.path.join(ROOT, "eval", out), "w"), indent=2)
    for k, v in res["briefs"].items():
        print(k, "rules P/R", v["rules"]["precision"], v["rules"]["recall"], "| llm P/R", v["llm"]["precision"],
              v["llm"]["recall"], "|", v["llm_parser_used"], v["llm_seconds"], "s", v["llm_tokens"], "tok")
        for lab in ("llm_missing", "llm_extra", "rules_missing", "rules_extra"):
            if v[lab]:
                print("    %s: %s" % (lab, v[lab]))
    print(res["totals"])


if __name__ == "__main__":
    main()
