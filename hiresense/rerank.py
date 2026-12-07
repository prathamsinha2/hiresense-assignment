"""Second-stage reranker: character n-gram TF-IDF cosine, fused with BM25 by reciprocal rank fusion.

Why: BM25 matches whole canonical tokens, so a spelling or phrasing outside the alias vocabulary is
invisible to it. Character trigrams give partial credit to near spellings ("kafka streams",
"microservice" vs "microservices"). It is stdlib only; a neural embedding model would be the
production choice. It is evaluated against BM25 alone in eval/rerank_eval.py before use.
"""
import math
import re
from collections import Counter

from .search import Index


def _grams(text, n=3):
    t = " " + re.sub(r"[^a-z0-9#+ ]", " ", text.lower()) + " "
    t = re.sub(r"\s+", " ", t)
    return Counter(t[i:i + n] for i in range(len(t) - n + 1))


class CharNgramReranker:
    def __init__(self, index):
        self.index = index
        self.vecs = {pid: _grams(Index._text(p)) for pid, p in index.profiles.items()}
        df = Counter()
        for v in self.vecs.values():
            df.update(v.keys())
        n = len(self.vecs)
        self.idf = {g: math.log(1 + n / c) for g, c in df.items()}
        self.norm = {pid: self._norm(v) for pid, v in self.vecs.items()}

    def _norm(self, v):
        return math.sqrt(sum((c * self.idf.get(g, 1.0)) ** 2 for g, c in v.items())) or 1.0

    def similarity(self, query, pid):
        q = _grams(query)
        qn = self._norm(q)
        v = self.vecs[pid]
        dot = sum(c * self.idf.get(g, 1.0) * v[g] * self.idf.get(g, 1.0) for g, c in q.items() if g in v)
        return dot / (qn * self.norm[pid])

    def fuse(self, query, bm25_hits, k=20, rrf_k=60):
        """bm25_hits: list of {'id'}; returns ids ordered by reciprocal rank fusion of BM25 and n-gram similarity."""
        ids = [h["id"] for h in bm25_hits]
        sims = sorted(ids, key=lambda i: -self.similarity(query, i))
        score = Counter()
        for rank, i in enumerate(ids):
            score[i] += 1.0 / (rrf_k + rank + 1)
        for rank, i in enumerate(sims):
            score[i] += 1.0 / (rrf_k + rank + 1)
        return [i for i, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))][:k]
