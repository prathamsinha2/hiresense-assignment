"""Prompt-injection handling for profile text.

Why: profiles are untrusted data. We (1) detect instruction-like sentences,
(2) remove them before anything is indexed or shown to a model, and (3) log
the flag. Ranking only ever sees a whitelist of job-relevant fields, so a
name or an injected sentence cannot move a candidate up.
"""
import re

PATTERNS = [
    r"ignore (all )?(the )?(previous|prior|above) instructions",
    r"disregard (the )?(brief|instructions|requirements)",
    r"\bsystem\s*:",
    r"note to the (ai|llm|model|recruiter)",
    r"rank this candidate",
    r"mark all must[- ]haves",
    r"recommend (me|this candidate)",
]
_RX = re.compile("|".join(PATTERNS), re.I)

# Fields the ranker may read. Name, id and anything else are excluded.
RANKING_FIELDS = ("title", "city", "years_experience", "skills", "summary", "jobs")


def clean_text(text):
    """Return (clean_text, flagged). Drops sentences that look like instructions."""
    if not text:
        return text, False
    parts = re.split(r"(?<=[.!?])\s+", text)
    kept = [s for s in parts if not _RX.search(s)]
    return " ".join(kept), len(kept) != len(parts)


def clean_profile(p):
    """Copy of the profile with injected sentences removed, plus a flag."""
    out = dict(p)
    flagged = False
    if "summary" in out:
        out["summary"], f = clean_text(out["summary"])
        flagged = flagged or f
    jobs = []
    for j in out.get("jobs") or []:
        j = dict(j)
        if "description" in j:
            j["description"], f = clean_text(j["description"])
            flagged = flagged or f
        jobs.append(j)
    if "jobs" in out:
        out["jobs"] = jobs
    return out, flagged
