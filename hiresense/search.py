"""BM25 keyword search over sanitised, whitelisted profile text.

Why BM25 first: it is the baseline the later semantic reranker must beat, it
needs no model or API, and it is fast. Skill-field tokens are repeated so a
listed skill counts, but evidence from job descriptions is checked separately
by the evidence scorer (a skills list alone is never proof).
"""
import json
import math
import re
from collections import Counter

from .normalize import ALIASES, canonical
from .sanitize import clean_profile

_TOKEN = re.compile(r"[a-z0-9#+._]+")


def _tokens(text):
    return _TOKEN.findall(text.lower())


def _canon_text(text):
    """Rewrite aliases to canonical single tokens so k8s and Kubernetes match."""
    low = " " + text.lower() + " "
    for canon, aliases in ALIASES.items():
        token = "sk_" + re.sub(r"[^a-z0-9]", "", canon.lower())
        for a in sorted(aliases, key=len, reverse=True):
            low = re.sub(r"(?<![a-z0-9#+.])" + re.escape(a) + r"(?![a-z0-9#+])", " " + token + " ", low)
    return low


def skill_token(skill):
    return "sk_" + re.sub(r"[^a-z0-9]", "", skill.lower())


class Index:
    def __init__(self, profiles):
        self.profiles = {}
        self.flagged = set()
        self.docs = {}
        for raw in profiles:
            p, flagged = clean_profile(raw)
            self.profiles[p["id"]] = p
            if flagged:
                self.flagged.add(p["id"])
            self.docs[p["id"]] = Counter(_tokens(_canon_text(self._text(p))))
        n = len(self.docs)
        self.avgdl = (sum(sum(d.values()) for d in self.docs.values()) / n) if n else 1
        df = Counter()
        for d in self.docs.values():
            df.update(d.keys())
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    @staticmethod
    def _text(p):
        # Whitelisted fields only: the name and id never reach the ranker.
        parts = [p.get("title", ""), p.get("summary", "")]
        parts += [" ".join(p.get("skills") or [])] * 2  # light boost for listed skills
        for j in p.get("jobs") or []:
            parts += [j.get("title", ""), j.get("description", "")]
        return " ".join(x for x in parts if x)

    @classmethod
    def from_file(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def search(self, terms, city=None, min_years=None, max_years=None, k=20, exclude=()):
        """terms: skill names or free words. Filters are hard filters when the
        profile has the field; a missing field is kept (unknown, not failed)."""
        q = []
        for t in terms:
            c = canonical(t)
            q.append(skill_token(c) if c else None)
            if not c:
                q.extend(_tokens(t))
        q = [t for t in q if t]
        k1, b = 1.5, 0.75
        out = []
        for pid, doc in self.docs.items():
            if pid in exclude:
                continue
            p = self.profiles[pid]
            # Remote or missing city is unknown, not a failure: keep it so it can be shown as provisional.
            if city and p.get("city") and p["city"].lower() not in (city.lower(), "remote"):
                continue
            y = p.get("years_experience")
            if y is not None and ((min_years is not None and y < min_years) or
                                  (max_years is not None and y > max_years)):
                continue
            dl = sum(doc.values())
            score, hit = 0.0, []
            for t in set(q):
                f = doc.get(t, 0)
                if f:
                    s = self.idf.get(t, 0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
                    score += s
                    hit.append(t)
            if score > 0:
                out.append({"id": pid, "score": round(score, 3), "matched": sorted(hit)})
        out.sort(key=lambda r: (-r["score"], r["id"]))
        return out[:k]
