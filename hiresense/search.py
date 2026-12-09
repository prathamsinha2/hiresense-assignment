"""BM25 keyword search over sanitised, whitelisted profile text.

Why BM25 first: it is the baseline the later semantic reranker must beat, it
needs no model or API, and it is fast. Skill-field tokens are repeated so a
listed skill counts, but evidence from job descriptions is checked separately
by the evidence scorer (a skills list alone is never proof).
"""
import heapq
import json
import math
import re
import time
from collections import Counter

from . import log
from .normalize import ALIASES, canonical
from .sanitize import clean_profile

L = log.get(__name__)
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
        t0 = time.perf_counter()
        self.profiles = {}
        self.flagged = set()
        self.docs = {}
        for raw in profiles:
            p, flagged = clean_profile(raw)
            self.profiles[p["id"]] = p
            if flagged:
                self.flagged.add(p["id"])
                L.debug("profile %s had instruction-like text: removed before indexing", p["id"])
            self.docs[p["id"]] = Counter(_tokens(_canon_text(self._text(p))))
        n = len(self.docs)
        self.avgdl = (sum(sum(d.values()) for d in self.docs.values()) / n) if n else 1
        df = Counter()
        for d in self.docs.values():
            df.update(d.keys())
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        # Inverted index: term -> [(doc id, term frequency)], and document lengths computed once.
        # A query now touches only the documents that contain a query term, not every document.
        self.dl = {pid: sum(d.values()) for pid, d in self.docs.items()}
        # Each posting stores the term's full BM25 contribution for that document, computed once at
        # index time (idf, tf and length are all fixed after the build). A query is then a sum of floats.
        k1, b = 1.5, 0.75
        self.postings = {}
        for pid, d in self.docs.items():
            norm = k1 * (1 - b + b * self.dl[pid] / self.avgdl)
            for t, f in d.items():
                self.postings.setdefault(t, []).append((pid, self.idf[t] * f * (k1 + 1) / (f + norm)))
        L.info("BM25 index built in %.0f ms: %d profiles, %d terms, avg length %.0f tokens, %d flagged for injection",
               (time.perf_counter() - t0) * 1000, n, len(self.postings), self.avgdl, len(self.flagged))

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

    def _query_terms(self, terms):
        q = []
        for t in terms:
            c = canonical(t)
            q.append(skill_token(c) if c else None)
            if not c:
                q.extend(_tokens(t))
        return sorted(set(t for t in q if t))

    def _passes(self, pid, city, min_years, max_years):
        p = self.profiles[pid]
        # Remote or missing city is unknown, not a failure: keep it so it can be shown as provisional.
        if city and p.get("city") and p["city"].lower() not in (city.lower(), "remote"):
            return False
        y = p.get("years_experience")
        return not (y is not None and ((min_years is not None and y < min_years) or
                                       (max_years is not None and y > max_years)))

    def search(self, terms, city=None, min_years=None, max_years=None, k=20, exclude=()):
        """BM25 over precomputed per-term impacts. Same scores and order as search_scan (tested).
        Work is proportional to the postings of the query terms, and the filters are applied only
        to the best-scoring candidates, not to every matching document.
        A missing city or years field is kept (unknown, not failed)."""
        scores, hit = {}, {}
        qterms = self._query_terms(terms)
        L.debug("search terms %s -> index tokens %s; filters city=%s years=%s-%s k=%d exclude=%d",
                terms, qterms, city, min_years, max_years, k, len(exclude))
        for t in qterms:
            for pid, imp in self.postings.get(t, ()):
                scores[pid] = scores.get(pid, 0.0) + imp
                hit.setdefault(pid, []).append(t)
        n_take = max(k * 4, 64)
        while True:
            top = heapq.nlargest(n_take, ((sc, pid) for pid, sc in scores.items() if sc > 0))
            top.sort(key=lambda x: (-round(x[0], 3), x[1]))  # exact tie-break: score desc, id asc
            out = [{"id": pid, "score": round(sc, 3), "matched": sorted(hit[pid])}
                   for sc, pid in top
                   if pid not in exclude and self._passes(pid, city, min_years, max_years)]
            if len(out) >= k or len(top) < n_take:
                break
            L.debug("only %d of the top %d passed the filters: widening to %d", len(out), n_take, n_take * 4)
            n_take *= 4
        L.debug("search: %d profiles matched a term, %d passed filters, returning %d",
                len(scores), len(out), min(k, len(out)))
        out.sort(key=lambda r: (-r["score"], r["id"]))
        return out[:k]

    def search_scan(self, terms, city=None, min_years=None, max_years=None, k=20, exclude=()):
        """Reference linear scan, kept to prove the index returns identical results.\n        terms: skill names or free words. Filters are hard filters when the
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
