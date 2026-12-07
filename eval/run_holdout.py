"""Score the system ONCE on the fresh, human-labelled held-out set.

Refuses to run until all 50 labels in labels_holdout/ are filled, so nobody can peek
or tune on it. Code is frozen at the git tag `frozen-before-holdout`.
Run: python3 eval/run_holdout.py   -> eval/results_holdout.json
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
import run_eval as R  # noqa: E402
from hiresense.search import Index  # noqa: E402

LAB = os.path.join(ROOT, "labels_holdout")
rows = {}
for bid in ("B1", "B2", "B3", "B4", "B5"):
    rows[bid] = list(csv.DictReader(open(os.path.join(LAB, "label_sheet_%s.csv" % bid))))
    bad = [r["profile_id"] for r in rows[bid] if r["label"].strip() not in ("0", "1", "2")]
    if bad:
        sys.exit("%s still has unlabelled rows %s. Finish all labels first." % (bid, bad))

R.IDX = Index(json.load(open(os.path.join(ROOT, "data_holdout", "profiles.json"))))
out, tot = {}, {"baseline": [0, 0], "improved": [0, 0]}
for b in R.BRIEFS:
    bid = b["id"]
    req = R.parse_rules(b["text"] + (" " + R.CLARIFY[bid] if bid in R.CLARIFY else ""))
    cls = {"baseline": R.all_class(R.run_baseline, req, req["must_haves"]),
           "improved": R.all_class(R.run_improved, req, req["must_haves"])}
    out[bid] = {"n": len(rows[bid])}
    for name, c in cls.items():
        ok = sum(1 for r in rows[bid] if c.get(r["profile_id"], 0) == int(r["label"]))
        out[bid][name] = round(ok / len(rows[bid]), 3)
        tot[name][0] += ok
        tot[name][1] += len(rows[bid])
out["all"] = {k: round(v[0] / v[1], 3) for k, v in tot.items()}
out["all"]["n"] = tot["improved"][1]
json.dump(out, open(os.path.join(HERE, "results_holdout.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
