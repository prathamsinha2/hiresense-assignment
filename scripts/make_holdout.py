"""Build a fresh held-out set the system was never tuned on.

Generates NEW profiles with a new seed into data_holdout/, then picks 10 per brief
(4 likely matches, 3 near misses, 3 random; plain keyword overlap, independent of the
agent) and writes labelling sheets plus readable files to label from.
Nothing here runs the agent. Run: python3 scripts/make_holdout.py
"""
import csv
import json
import os
import random
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "data_holdout")
LAB = os.path.join(ROOT, "labels_holdout")
SEED = 2027
sys.path.insert(0, os.path.dirname(__file__))
from make_label_sheets import KEYWORDS, text_of  # noqa: E402


def readable(p):
    lines = ["### %s: %s, %s" % (p["id"], p.get("title") or "(no title)", p.get("city") or "(no city)"),
             "Declared years: %s" % p.get("years_experience"),
             "Skills list: %s" % ", ".join(p.get("skills") or []),
             "Summary: %s" % (p.get("summary") or "")]
    for j in p.get("jobs") or []:
        lines.append("- %s | %s | %s to %s: %s" % (j.get("company"), j.get("title"), j.get("start"),
                                                  j.get("end") or "now", j.get("description")))
    if not p.get("jobs"):
        lines.append("- (no jobs listed)")
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LAB, exist_ok=True)
    subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "generate_data.py"),
                           "--seed", str(SEED), "--out", OUT])
    profiles = json.load(open(os.path.join(OUT, "profiles.json")))
    briefs = {b["id"]: b for b in json.load(open(os.path.join(OUT, "briefs.json")))}
    clar = json.load(open(os.path.join(ROOT, "data", "clarifications.json")))
    for bid, kws in KEYWORDS.items():
        rng = random.Random("holdout" + bid)
        scored = sorted(profiles, key=lambda p: -sum(k in text_of(p) for k in kws))
        top = scored[:4]
        near = [p for p in scored[4:] if any(k in text_of(p) for k in kws)]
        near = rng.sample(near, 3)
        used = {p["id"] for p in top + near}
        rand = rng.sample([p for p in profiles if p["id"] not in used], 3)
        chosen = top + near + rand
        rng.shuffle(chosen)
        with open(os.path.join(LAB, "label_sheet_%s.csv" % bid), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["profile_id", "split", "label", "must_have_verdicts", "notes"])
            for p in chosen:
                w.writerow([p["id"], "fresh_holdout", "", "", ""])
        brief = briefs[bid]["text"] + ((" CLARIFIED ANSWER: " + clar[bid]) if bid in clar else "")
        with open(os.path.join(LAB, "READ_%s.md" % bid), "w") as f:
            f.write("# %s: profiles to label\n\nBRIEF: %s\n\nRules: see labels/RUBRIC.md. "
                    "Score 2 = every must-have met, 1 = none failed but one unknown, 0 = one clearly failed.\n"
                    "Type the score in labels_holdout/label_sheet_%s.csv.\n\n" % (bid, brief, bid))
            f.write("\n\n".join(readable(p) for p in chosen) + "\n")
        print(bid, [p["id"] for p in chosen])


if __name__ == "__main__":
    main()
