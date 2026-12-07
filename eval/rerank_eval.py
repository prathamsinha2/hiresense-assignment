"""Does the character n-gram reranker beat BM25 alone at retrieving relevant candidates?

Relevant = silver-oracle class qualified or provisional (not a human label). Candidate pool = BM25 top-60,
the same pool the agent assesses. Metric: recall@10 and recall@20 of relevant candidates.
Run: python3 eval/rerank_eval.py
"""
import json
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import run_eval as R  # noqa: E402
from hiresense.rerank import CharNgramReranker  # noqa: E402

rr = CharNgramReranker(R.IDX)
out, tot = {}, {"bm25": [0, 0, 0], "fused": [0, 0, 0]}
for b in R.BRIEFS:
    bid = b["id"]
    req = R.parse_rules(b["text"] + (" " + R.CLARIFY[bid] if bid in R.CLARIFY else ""))
    must = req["must_haves"]
    oc = {pid: R.klass(R.oracle_verdicts(pid, R.IDX.profiles[pid], must)) for pid in R.IDX.profiles}
    rel = {p for p, c in oc.items() if c >= 1}
    terms = [s for m in must if m["kind"] == "skill" for s in (m.get("any_of") or [m["name"]])]
    hits = R.IDX.search(terms, k=60)
    fused = rr.fuse(b["text"], hits, k=60)
    row = {"relevant": len(rel)}
    for name, ids in (("bm25", [h["id"] for h in hits]), ("fused", fused)):
        for k in (10, 20):
            row["%s_recall@%d" % (name, k)] = round(len(rel & set(ids[:k])) / len(rel), 3) if rel else None
        tot[name][0] += len(rel & set(ids[:10])); tot[name][1] += len(rel & set(ids[:20])); tot[name][2] += len(rel)
    out[bid] = row
    print(bid, row)
out["all"] = {n: {"recall@10": round(v[0] / v[2], 3), "recall@20": round(v[1] / v[2], 3)} for n, v in tot.items()}
print(out["all"])
json.dump(out, open(os.path.join(HERE, "rerank_results.json"), "w"), indent=2)
