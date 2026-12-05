"""Assess one profile against the must-haves: met / not_met / unknown + exact evidence.

What code decides here (not the LLM): every verdict. Rules:
  * a skill is MET only if a job sentence shows hands-on use (classifier) in a
    job that ended no more than RECENT_YEARS before the as-of date;
  * a skills-list entry alone, a stale job, or a contradiction is UNKNOWN;
  * an adjacent skill (RabbitMQ for Kafka) never counts, so the verdict is NOT_MET
    if the profile has real work history and nothing for the skill;
  * every quote is a substring of the profile, checked by code.
"""
import re

from .config import AS_OF
from .evidence import EvidenceModel
from .normalize import ALIASES, canonical, find_skills

RECENT_YEARS = 5
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = EvidenceModel.load()
    return _MODEL


def _months(ym):
    y, m = ym.split("-")
    return int(y) * 12 + int(m)


def job_span(job):
    """(start, end) in months, or None if missing or contradictory (end before start)."""
    try:
        s = _months(job["start"])
        e = _months(job["end"]) if job.get("end") else _months(AS_OF)
    except (KeyError, ValueError, AttributeError):
        return None
    return None if e < s else (s, e)


def years_from_jobs(jobs):
    """Total years from valid job spans (overlaps merged). None if no valid span."""
    spans = sorted(x for x in (job_span(j) for j in jobs or []) if x)
    if not spans:
        return None
    total, cur_s, cur_e = 0, spans[0][0], spans[0][1]
    for s, e in spans[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    total += cur_e - cur_s
    return round(total / 12.0, 1)


def _sentences(job):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\.\s+", job.get("description", "") or "") if s.strip()]


def skill_verdict(p, skill, use_classifier=True):
    """Return dict(verdict, evidence, reason). evidence = exact quote + where."""
    aliases = ALIASES.get(skill, [skill.lower()])
    jobs = p.get("jobs") or []
    listed = any(canonical(s) == skill or s.lower() in aliases for s in (p.get("skills") or []))
    stale_hit = None
    bad_dates = False
    for idx, job in enumerate(jobs):
        span = job_span(job)
        for sent in _sentences(job):
            if skill not in find_skills(sent):
                continue
            alias = next((a for a in aliases if a in sent.lower()), skill)
            hands_on = model().predict(sent, alias) == 1 if use_classifier else True
            if not hands_on:
                continue
            ev = {"quote": sent, "job_index": idx, "company": job.get("company")}
            if span is None:
                bad_dates = True
                stale_hit = stale_hit or ev
                continue
            if _months(AS_OF) - span[1] > RECENT_YEARS * 12:
                stale_hit = stale_hit or ev
                continue
            return {"verdict": "met", "evidence": ev, "reason": "hands-on use in a recent job"}
    if bad_dates:
        return {"verdict": "unknown", "evidence": stale_hit, "reason": "job dates are contradictory or missing"}
    if stale_hit:
        return {"verdict": "unknown", "evidence": stale_hit, "reason": "last hands-on use is older than %d years" % RECENT_YEARS}
    if listed:
        return {"verdict": "unknown", "evidence": None, "reason": "listed in skills but no job shows it"}
    if not jobs:
        return {"verdict": "unknown", "evidence": None, "reason": "no work history to check"}
    return {"verdict": "not_met", "evidence": None, "reason": "no evidence of the skill in work history"}


def years_verdict(p, lo, hi):
    declared = p.get("years_experience")
    from_jobs = years_from_jobs(p.get("jobs"))
    if from_jobs is None and declared is None:
        return {"verdict": "unknown", "evidence": None, "reason": "no years or valid dates"}
    if from_jobs is not None and declared is not None and abs(from_jobs - declared) > 3:
        return {"verdict": "unknown", "evidence": {"declared": declared, "from_jobs": from_jobs},
                "reason": "declared years contradict job dates"}
    val = from_jobs if from_jobs is not None else declared
    ok = val >= lo and (hi is None or val <= hi)
    return {"verdict": "met" if ok else "not_met",
            "evidence": {"declared": declared, "from_jobs": from_jobs},
            "reason": "%s years vs required %s-%s" % (val, lo, hi if hi is not None else "+")}


def city_verdict(p, names):
    c = p.get("city")
    if not c:
        return {"verdict": "unknown", "evidence": None, "reason": "city missing"}
    if c in names:
        return {"verdict": "met", "evidence": {"city": c}, "reason": "city matches"}
    if c == "Remote":
        return {"verdict": "unknown", "evidence": {"city": c}, "reason": "remote, location flexibility not stated"}
    return {"verdict": "not_met", "evidence": {"city": c}, "reason": "city does not match"}


def leadership_verdict(p):
    for idx, job in enumerate(p.get("jobs") or []):
        for sent in _sentences(job):
            m = re.search(r"\bled a team of (\d+)", sent, re.I)
            if m and int(m.group(1)) >= 3:
                return {"verdict": "met", "evidence": {"quote": sent, "job_index": idx},
                        "reason": "led a team of %s" % m.group(1)}
    if not p.get("jobs"):
        return {"verdict": "unknown", "evidence": None, "reason": "no work history to check"}
    return {"verdict": "unknown", "evidence": None, "reason": "no statement of leading a team of 3 or more"}


def assess(p, must_haves, use_classifier=True):
    """must_haves: list of requirement dicts. Returns list of verdict dicts, one per must-have.
    A must-have with kind=skill and an `any_of` list is met if ANY listed skill is met."""
    out = []
    for m in must_haves:
        kind = m["kind"]
        if kind == "skill" and m.get("any_of"):
            subs = [skill_verdict(p, s, use_classifier) for s in m["any_of"]]
            best = next((v for v in subs if v["verdict"] == "met"), None) \
                or next((v for v in subs if v["verdict"] == "unknown"), None) or subs[0]
            v = dict(best)
        elif kind == "skill":
            v = skill_verdict(p, m["name"], use_classifier)
        elif kind == "years":
            v = years_verdict(p, m["min"], m.get("max"))
        elif kind == "city":
            v = city_verdict(p, m["names"])
        elif kind == "leadership":
            v = leadership_verdict(p)
        else:
            v = {"verdict": "unknown", "evidence": None, "reason": "unsupported requirement kind"}
        v["requirement"] = m
        out.append(v)
    return out


def evidence_is_real(p, verdict):
    """Safety check: a quoted sentence must exist verbatim in the profile's job text."""
    ev = verdict.get("evidence")
    if not ev or "quote" not in ev:
        return True
    return any(ev["quote"] in (j.get("description") or "") for j in p.get("jobs") or [])
