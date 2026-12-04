"""Build blank labelling sheets: 30 profiles per brief.

Sampling is deliberately independent of the agent (plain keyword overlap) so
the labels cannot be biased toward what the agent finds. Mix per brief:
12 likely matches, 10 near misses, 8 random. 20 go to the 'dev' split (usable
for tuning) and 10 to 'heldout' (never looked at while tuning).

Run: python3 scripts/make_label_sheets.py
"""
import csv
import json
import os
import random

ROOT = os.path.join(os.path.dirname(__file__), "..")
KEYWORDS = {
    "B1": ["java", "kafka", "distributed"],
    "B2": ["sql", "python", "spark", "airflow", "data"],
    "B3": ["python", "kubernetes", "feature store", "streaming", "airflow"],
    "B4": ["rust", "kafka", "pci", "leadership"],
    "B5": ["go", "kubernetes", "docker", "java", "c#", "python"],
}


def text_of(p):
    parts = [" ".join(p.get("skills", [])), p.get("summary", "")]
    parts += [j.get("description", "") for j in p.get("jobs", [])]
    return " ".join(parts).lower()


def main():
    profiles = json.load(open(os.path.join(ROOT, "data", "profiles.json")))
    os.makedirs(os.path.join(ROOT, "labels"), exist_ok=True)
    for bid, kws in KEYWORDS.items():
        rng = random.Random(bid)  # fixed per brief, so sheets are stable
        scored = sorted(profiles, key=lambda p: -sum(k in text_of(p) for k in kws))
        top = scored[:12]
        rest = scored[12:]
        near = [p for p in rest if any(k in text_of(p) for k in kws)]
        near = rng.sample(near, min(10, len(near)))
        used = {p["id"] for p in top + near}
        rand = rng.sample([p for p in profiles if p["id"] not in used], 8)
        chosen = top + near + rand
        rng.shuffle(chosen)
        heldout = {p["id"] for p in chosen[:10]}
        path = os.path.join(ROOT, "labels", "label_sheet_%s.csv" % bid)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["profile_id", "split", "label", "must_have_verdicts", "notes"])
            for p in chosen:
                w.writerow([p["id"], "heldout" if p["id"] in heldout else "dev", "", "", ""])
        print(path, len(chosen))


if __name__ == "__main__":
    main()
