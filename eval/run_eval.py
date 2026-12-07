"""Baseline vs improved, scored against a silver oracle (and human labels if present).

Baseline : BM25 retrieval, then keyword presence (skill in list or description, any
           date, any wording) and declared years/city. Ranked by BM25 score.
Improved : the agent (evidence classifier, recency, contradictions, adaptive search).

Silver oracle: derived from data/truth.json (what each job description truly
shows, kept in step with planted defects). It is NOT human judgement; the
human labels in labels/ are the gold standard once filled in.

Run: python3 eval/run_eval.py [--runs 20]    -> eval/results.json and a printed table
"""
import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from hiresense.agent import Agent  # noqa: E402
from hiresense.assess import _months, job_span, years_from_jobs  # noqa: E402
from hiresense.brief import parse_rules  # noqa: E402
from hiresense.config import AS_OF  # noqa: E402
from hiresense.normalize import ALIASES, canonical  # noqa: E402
from hiresense.sanitize import clean_profile  # noqa: E402
from hiresense.search import Index  # noqa: E402

CLARIFY = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "clarifications.json")))
PROFILES = json.load(open(os.path.join(ROOT, "data", "profiles.json")))
TRUTH = json.load(open(os.path.join(ROOT, "data", "truth.json")))
BRIEFS = json.load(open(os.path.join(ROOT, "data", "briefs.json")))
IDX = Index(PROFILES)
LABEL = {"met": 2, "unknown": 1, "not_met": 0}


# ---------------- silver oracle ----------------
def oracle_skill(pid, p, skill):
    tj = TRUTH[pid].get("jobs")
    if tj is None or not p.get("jobs"):
        return "unknown"
    stale = False
    for job, skills in zip(p["jobs"], tj):
        if skill not in skills:
            continue
        span = job_span(job)
        if span is None:
            return "unknown"
        if _months(AS_OF) - span[1] > 60:
            stale = True
            continue
        return "met"
    listed = any(canonical(s) == skill for s in p.get("skills", []))
    return "unknown" if (stale or listed) else "not_met"


def oracle_verdicts(pid, p, must):
    out = []
    for m in must:
        k = m["kind"]
        if k == "skill":
            names = m.get("any_of") or [m["name"]]
            vs = [oracle_skill(pid, p, n) for n in names]
            out.append("met" if "met" in vs else ("unknown" if "unknown" in vs else "not_met"))
        elif k == "years":
            if TRUTH[pid].get("contradictory"):
                out.append("unknown")
                continue
            y = years_from_jobs(p.get("jobs")) if p.get("jobs") else p.get("years_experience")
            if y is None:
                out.append("unknown")
            else:
                out.append("met" if y >= m["min"] and (m.get("max") is None or y <= m["max"]) else "not_met")
        elif k == "city":
            c = p.get("city")
            out.append("unknown" if (not c or c == "Remote") else ("met" if c in m["names"] else "not_met"))
        elif k == "leadership":
            out.append(oracle_skill(pid, p, "Team Leadership"))
    return out


def klass(vs):
    if "not_met" in vs:
        return 0
    return 2 if all(v == "met" for v in vs) else 1


# ---------------- baseline ----------------
def baseline_verdicts(p, must):
    text = " ".join([" ".join(p.get("skills") or []), p.get("summary") or ""] +
                    [j.get("description") or "" for j in p.get("jobs") or []]).lower()
    out = []
    for m in must:
        k = m["kind"]
        if k == "skill":
            names = m.get("any_of") or [m["name"]]
            present = any(a in text for n in names for a in ALIASES.get(n, [n.lower()]))
            out.append("met" if present else "not_met")
        elif k == "years":
            y = p.get("years_experience")
            out.append("unknown" if y is None else ("met" if y >= m["min"] and (m.get("max") is None or y <= m["max"]) else "not_met"))
        elif k == "city":
            c = p.get("city")
            out.append("unknown" if not c else ("met" if c in m["names"] else "not_met"))
        else:
            out.append("met" if "led a team" in text or "leadership" in text else "not_met")
    return out


def run_baseline(req):
    must = req["must_haves"]
    terms = [s for m in must if m["kind"] == "skill" for s in (m.get("any_of") or [m["name"]])]
    hits = IDX.search(terms, k=60)
    rows = []
    for h in hits:
        p = IDX.profiles[h["id"]]
        vs = baseline_verdicts(p, must)
        rows.append({"id": h["id"], "klass": klass(vs), "verdicts": vs, "score": h["score"]})
    ranked = sorted([r for r in rows if r["klass"] == 2], key=lambda r: (-r["score"], r["id"]))
    return {"shortlist": [r["id"] for r in ranked[:5]], "assessed": {r["id"]: r["verdicts"] for r in rows}}


def run_improved(req):
    res = Agent(IDX).run(req)
    assessed = {}
    for key in ("shortlist", "provisional"):
        for r in res[key]:
            assessed[r["id"]] = [v["verdict"] for v in r["verdicts"]]
    num = {"qualified": 2, "provisional": 1, "failed": 0}
    return {"shortlist": [r["id"] for r in res["shortlist"]], "assessed": assessed, "res": res,
            "classes": {pid: num[k] for pid, k in res["class_by_id"].items()}}


# ---------------- metrics ----------------
def ndcg(ids, gain, k=5):
    dcg = sum((2 ** gain.get(i, 0) - 1) / math.log2(n + 2) for n, i in enumerate(ids[:k]))
    ideal = sorted(gain.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(n + 2) for n, g in enumerate(ideal))
    return dcg / idcg if idcg else 1.0


def score_system(name, run, req, oracle_cls, oracle_v):
    out = run(req)
    sl = out["shortlist"]
    gold_q = {i for i, c in oracle_cls.items() if c == 2}
    p5 = (sum(1 for i in sl if oracle_cls.get(i) == 2) / len(sl)) if sl else None
    recall = (sum(1 for i in sl if i in gold_q) / min(5, len(gold_q))) if gold_q else None
    violations = sum(1 for i in sl if oracle_cls.get(i, 0) == 0)
    false_met = sum(1 for i in sl if oracle_cls.get(i) == 1)
    n_v = n_ok = 0
    for pid, vs in out["assessed"].items():
        for a, b in zip(vs, oracle_v[pid]):
            n_v += 1
            n_ok += (a == b)
    return {"shortlist": sl, "precision_at_5": p5, "recall_at_5": recall,
            "ndcg_at_5": round(ndcg(sl, {i: (1 if c == 2 else 0) for i, c in oracle_cls.items()}), 3),
            "constraint_violations": violations, "unqualified_in_shortlist": false_met,
            "evidence_accuracy": round(n_ok / n_v, 3) if n_v else None,
            "candidates_assessed": len(out["assessed"])}


def human_agreement(bid, systems):
    """Agreement with human labels (if filled in), split dev vs heldout."""
    path = os.path.join(ROOT, "labels", "label_sheet_%s.csv" % bid)
    rows = [r for r in csv.DictReader(open(path)) if r["label"].strip() in ("0", "1", "2")]
    if not rows:
        return None
    out = {}
    for split in ("dev", "heldout"):
        sub = [r for r in rows if r["split"] == split]
        if not sub:
            continue
        out[split] = {"n": len(sub)}
        for name, cls in systems.items():
            out[split][name] = round(sum(1 for r in sub if cls.get(r["profile_id"], 0) == int(r["label"])) / len(sub), 3)
    return out


def all_class(run, req, must):
    """Class of every profile under a system (profiles never retrieved count as failed)."""
    out = run(req)
    if "classes" in out:  # every candidate the agent classified, not only the top-5 / top-10 lists
        return out["classes"]
    return {pid: klass(vs) for pid, vs in out["assessed"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    a = ap.parse_args()
    results = {"as_of": AS_OF, "profiles": len(PROFILES), "runs_per_brief": a.runs,
               "conditions": "offline, no network, no LLM calls, %s, python %s, single process, warm index"
                             % (platform.platform(), platform.python_version()), "briefs": {}}
    for b in BRIEFS:
        # vague briefs are evaluated after the scripted recruiter answer, as in a real session
        req = parse_rules(b["text"] + (" " + CLARIFY[b["id"]] if b["id"] in CLARIFY else ""))
        must = req["must_haves"]
        clean = {pid: clean_profile(p)[0] for pid, p in IDX.profiles.items()}
        ov = {pid: oracle_verdicts(pid, clean[pid], must) for pid in clean}
        oc = {pid: klass(v) for pid, v in ov.items()}
        entry = {"oracle_qualified": sum(1 for c in oc.values() if c == 2),
                 "oracle_provisional": sum(1 for c in oc.values() if c == 1)}
        lat = {}
        for name, fn in (("baseline", run_baseline), ("improved", run_improved)):
            ts = []
            for _ in range(a.runs):
                t0 = time.perf_counter()
                fn(req)
                ts.append((time.perf_counter() - t0) * 1000)
            first = ts[0]
            ts.sort()
            lat[name] = {"cold_first_run_ms": round(first, 1), "median_ms": round(statistics.median(ts), 1),
                         "p95_ms": round(ts[min(len(ts) - 1, int(math.ceil(0.95 * len(ts))) - 1)], 1)}
            entry[name] = score_system(name, fn, req, oc, ov)
            entry[name].update(lat[name])
            entry[name].update({"llm_calls": 0, "tokens": 0, "cost_usd": 0.0})
        entry["human_label_agreement"] = human_agreement(
            b["id"], {"baseline": all_class(run_baseline, req, must), "improved": all_class(run_improved, req, must)})
        results["briefs"][b["id"]] = entry
    json.dump(results, open(os.path.join(ROOT, "eval", "results.json"), "w"), indent=2)
    cols = ["precision_at_5", "recall_at_5", "ndcg_at_5", "constraint_violations", "unqualified_in_shortlist",
            "evidence_accuracy", "median_ms", "p95_ms"]
    print("brief system   " + " ".join("%-10s" % c[:10] for c in cols))
    for bid, e in results["briefs"].items():
        print("%s (oracle q=%d p=%d)" % (bid, e["oracle_qualified"], e["oracle_provisional"]))
        for s in ("baseline", "improved"):
            print("   %-9s" % s + " ".join("%-10s" % (e[s][c] if e[s][c] is not None else "n/a") for c in cols))


if __name__ == "__main__":
    main()
