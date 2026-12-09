"""Search latency vs corpus size: linear scan against the inverted index.

The 300 real profiles are cloned to N synthetic ones (same text, new ids). This measures search cost only;
the clone keeps the real term distribution but not real diversity, so treat it as a lower bound on index
build memory and a fair test of query latency scaling. Run: python3 eval/scale_bench.py [sizes...]
"""
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from hiresense.search import Index  # noqa: E402

base = Index.from_file(os.path.join(HERE, "..", "data", "profiles.json"))
QUERIES = [["Java", "Kafka"], ["Python", "SQL"], ["Kubernetes", "Docker"], ["Data Engineering", "Spark"], ["Go"]]


def inflate(n):
    ix = Index.__new__(Index)
    ix.profiles, ix.docs, ix.flagged = {}, {}, set()
    pids = list(base.docs)
    for i in range(n):
        src = pids[i % len(pids)]
        pid = "%s-%d" % (src, i)
        p = dict(base.profiles[src]); p["id"] = pid
        ix.profiles[pid] = p
        ix.docs[pid] = base.docs[src]          # share the counter: memory-light, same distribution
    N = len(ix.docs)
    ix.avgdl = sum(sum(d.values()) for d in base.docs.values()) / len(base.docs)
    df = {}
    for pid, d in ix.docs.items():
        for t in d:
            df[t] = df.get(t, 0) + 1
    ix.idf = {t: math.log(1 + (N - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    ix.dl = {pid: sum(d.values()) for pid, d in ix.docs.items()}
    ix.postings = {}
    for pid, d in ix.docs.items():
        norm = 1.5 * (1 - 0.75 + 0.75 * ix.dl[pid] / ix.avgdl)
        for t, f in d.items():
            ix.postings.setdefault(t, []).append((pid, ix.idf[t] * f * 2.5 / (f + norm)))
    return ix


def ms(fn, reps):
    out = []
    for _ in range(reps):
        for q in QUERIES:
            t = time.perf_counter(); fn(q); out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out), max(out)


rows = []
for n in [int(x) for x in sys.argv[1:]] or [300, 10000, 100000]:
    ix = inflate(n)
    reps = 1 if n >= 100000 else 3
    scan = ms(lambda q: ix.search_scan(q, k=60), reps)
    inv = ms(lambda q: ix.search(q, k=60), 5)
    rows.append({"profiles": n, "scan_median_ms": round(scan[0], 1), "index_median_ms": round(inv[0], 1),
                 "speedup": round(scan[0] / inv[0], 1)})
    print(rows[-1], flush=True)
json.dump(rows, open(os.path.join(HERE, "scale_results.json"), "w"), indent=2)
