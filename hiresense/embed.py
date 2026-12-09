"""Dense (embedding) retrieval and hybrid fusion with BM25.

Why this exists: BM25 only matches words. A recruiter who writes "message broker experience" will not match
a profile that says "Kafka". An embedding model maps both to nearby vectors, so meaning matches without an
alias table. Embeddings come from the same OpenAI-compatible endpoint as the LLM (POST /embeddings), using
stdlib urllib only. Vectors are cached on disk (keyed by model + text hash) so a profile is embedded once.

Scale note: this scores every vector (exact search). That is fine for thousands of profiles. At millions you
replace `DenseIndex.search` with an approximate index (HNSW) in a vector store; the interface stays the same.
"""
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request

from . import log

L = log.get(__name__)

DIM = 256  # Matryoshka-style truncation supported by gemini-embedding-001: 12x smaller than 3072, tiny quality cost


class EmbedError(Exception):
    pass


class Embedder:
    def __init__(self, settings, model="gemini-embedding-001", dim=DIM, cache_path=None, batch=20):
        self.s, self.model, self.dim, self.batch = settings, model, dim, batch
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            self.cache = json.load(open(cache_path))
        self.calls = 0

    def _k(self, text):
        return hashlib.sha256(("%s|%d|%s" % (self.model, self.dim, text)).encode()).hexdigest()[:24]

    @property
    def can_call(self):
        return bool(self.s.api_key)

    def embed(self, texts):
        """Returns a unit-length vector per text. Cached texts cost nothing; the rest are batched."""
        need = [t for t in dict.fromkeys(texts) if self._k(t) not in self.cache]
        L.debug("embed %d texts: %d cached, %d to fetch", len(texts), len(texts) - len(need), len(need))
        if need and not self.can_call:
            raise EmbedError("no API key and %d texts are not in the embedding cache" % len(need))
        for i in range(0, len(need), self.batch):
            chunk = need[i:i + self.batch]
            for t, v in zip(chunk, self._call(chunk)):
                self.cache[self._k(t)] = [round(x, 5) for x in v]
            if self.cache_path:  # save per batch so a rate limit or crash never loses finished work
                json.dump(self.cache, open(self.cache_path, "w"))
        return [self.cache[self._k(t)] for t in texts]

    def _call(self, chunk):
        body = json.dumps({"model": self.model, "input": chunk, "dimensions": self.dim}).encode()
        req = urllib.request.Request(self.s.base_url.rstrip("/") + "/embeddings", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.s.api_key})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.load(r)["data"]
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503) and attempt < 5:
                    L.warning("embedding HTTP %d, retry %d in %ds", e.code, attempt + 1, min(60, 5 * 2 ** attempt))
                    time.sleep(min(60, 5 * 2 ** attempt))  # exponential backoff on rate limit / overload
                    continue
                raise EmbedError("embedding call failed: HTTP %d" % e.code)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as e:
                raise EmbedError("embedding call failed: %s" % e)
        self.calls += 1
        L.info("embedding call %d: %d texts, %d dims", self.calls, len(chunk), self.dim)
        out = []
        for d in sorted(data, key=lambda d: d.get("index", 0)):  # stable: keeps response order if no index
            v = d["embedding"][:self.dim]
            n = math.sqrt(sum(x * x for x in v)) or 1.0  # truncated vectors must be re-normalised
            out.append([x / n for x in v])
        return out


class DenseIndex:
    """Vectors for the same sanitised, whitelisted text BM25 indexes (never the name or id)."""

    def __init__(self, index, embedder):
        self.index, self.emb = index, embedder
        ids = list(index.profiles)
        vecs = embedder.embed([index._text(index.profiles[i]) for i in ids])
        self.ids, self.vecs = ids, vecs

    def search(self, query, k=60, allowed=None, exclude=()):
        q = self.emb.embed([query])[0]
        scored = []
        for pid, v in zip(self.ids, self.vecs):
            if pid in exclude or (allowed is not None and pid not in allowed):
                continue
            scored.append((sum(a * b for a, b in zip(q, v)), pid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"id": pid, "score": round(s, 4)} for s, pid in scored[:k]]


def rrf(lists, k=60, top=60):
    """Reciprocal rank fusion: score = sum of 1/(k + rank) over each ranked list. Needs no score calibration,
    which matters because BM25 scores and cosine similarities live on different scales."""
    score = {}
    for lst in lists:
        for rank, h in enumerate(lst, 1):
            score[h["id"]] = score.get(h["id"], 0.0) + 1.0 / (k + rank)
    ranked = sorted(score.items(), key=lambda x: (-x[1], x[0]))
    return [{"id": pid, "score": round(s, 5)} for pid, s in ranked[:top]]
