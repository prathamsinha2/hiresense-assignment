"""Train the evidence classifier and report baseline vs model.

Splits: train on hand-written templates; evaluate on (a) unseen hand-written
templates and (b) real sentences from the generated profiles, labelled by the
generator's ground truth (truth.json). Run: python3 scripts/train_evidence.py
"""
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from hiresense import evidence_data as D  # noqa: E402
from hiresense.evidence import EvidenceModel, metrics  # noqa: E402
from hiresense.normalize import ALIASES, find_skills  # noqa: E402
from hiresense.sanitize import clean_profile  # noqa: E402


def corpus_pairs():
    """(skill, sentence, label): label 1 iff the generator says that job really shows the skill."""
    profiles = json.load(open(os.path.join(ROOT, "data", "profiles.json")))
    truth = json.load(open(os.path.join(ROOT, "data", "truth.json")))
    out = []
    for p in profiles:
        tj = truth[p["id"]].get("jobs")
        if not tj or not p.get("jobs"):
            continue
        p, _ = clean_profile(p)
        for j, job in zip(tj, p["jobs"]):
            for sent in job.get("description", "").split(". "):
                for sk in find_skills(sent):
                    alias = next((a for a in ALIASES[sk] if a in sent.lower()), sk)
                    out.append((alias, sent, 1 if sk in j else 0))
    return out


def report(name, pairs, model):
    base = [(y, 1) for _, _, y in pairs]  # baseline: any mention counts as evidence
    mod = [(y, model.predict(s, sk)) for sk, s, y in pairs]
    print("%-28s baseline %s" % (name, metrics(base)))
    print("%-28s model    %s" % ("", metrics(mod)))
    return {"baseline": metrics(base), "model": metrics(mod)}


if __name__ == "__main__":
    model = EvidenceModel().fit(D.train_set_v2())
    model.save()
    res = {"v4_clean_heldout": report("V4 held-out (clean, used once)", D.v4_test_set(), model),
           "v3_not_clean_for_cue": report("V3 (words overlap the cue lexicon)", D.v3_test_set(), model),
           "v2_not_clean": report("V2 (looked at before retraining)", D.v2_test_set(), model),
           "final_heldout_v1_reused": report("V1 final (reused)", D.final_set(), model),
           "unseen_templates": report("unseen templates", D.test_set(), model),
           "generated_profiles": report("generated profile sentences", corpus_pairs(), model)}
    json.dump(res, open(os.path.join(ROOT, "models", "evidence_report.json"), "w"), indent=2)
