"""Does dense retrieval find relevant profiles that BM25 misses when the query does not use the skill's name?

Each query is a plain-language description a recruiter might write, with no skill name or alias in it.
Relevant profiles = those whose hidden ground truth (the silver oracle) says the skill was used hands-on and
recently, for any skill in the query's group. The grouping of skills per query is my judgment, not a human
label. Metrics: recall@20, recall@60 and precision@20 against that relevant set (precision@20 is the fairer one when the relevant set is larger than 20).
Run: python3 eval/semantic_eval.py        (needs the embedding cache or an API key)
"""
import json
import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import run_eval as R  # noqa: E402
from hiresense.config import Settings  # noqa: E402
from hiresense.embed import DenseIndex, Embedder, rrf  # noqa: E402
from hiresense.search import _tokens  # noqa: E402

QUERIES = [
    ("message broker and event-driven architecture experience", ["Kafka", "Pulsar", "RabbitMQ"]),
    ("running containers in production with automatic scaling", ["Kubernetes"]),
    ("packaging applications into containers with automated builds", ["Docker"]),
    ("large-scale batch data processing", ["Spark"]),
    ("scheduling and orchestrating data workflows", ["Airflow"]),
    ("building systems that scale across regions and survive failures", ["Distributed Systems"]),
    ("putting machine learning models into production", ["Machine Learning", "Feature Store"]),
    ("payment compliance and passing security audits", ["PCI-DSS"]),
    ("fast backend services with remote procedure calls", ["Go"]),
    ("designing relational databases and tuning slow queries", ["SQL"]),
    ("managing engineers, hiring and mentoring", ["Team Leadership"]),
    ("processing data continuously as it arrives", ["Streaming"]),
]
emb = Embedder(Settings(), cache_path=os.path.join(HERE, "..", "data", "embeddings_cache.json"))
dense = DenseIndex(R.IDX, emb)
res = {"bm25": [0, 0, 0, 0], "dense": [0, 0, 0, 0], "hybrid": [0, 0, 0, 0]}  # hits@20, hits@60, relevant, queries
rows = []
for q, skills in QUERIES:
    rel = {pid for pid, p in R.IDX.profiles.items() if any(R.oracle_skill(pid, p, s) == "met" for s in skills)}
    if not rel:
        continue
    bm = R.IDX.search(_tokens(q), k=60)
    de = dense.search(q, k=60)
    hy = rrf([bm, de], top=60)
    row = {"query": q, "relevant": len(rel)}
    for name, lst in (("bm25", bm), ("dense", de), ("hybrid", hy)):
        ids = [h["id"] for h in lst]
        r20, r60 = len(rel & set(ids[:20])) / len(rel), len(rel & set(ids[:60])) / len(rel)
        row[name] = [round(r20, 2), round(r60, 2)]
        res[name][0] += len(rel & set(ids[:20])); res[name][1] += len(rel & set(ids[:60])); res[name][2] += len(rel); res[name][3] += 1
    rows.append(row)
    print("%-62s rel=%3d  bm25 %s  dense %s  hybrid %s" % (q[:62], len(rel), row["bm25"], row["dense"], row["hybrid"]))
summary = {n: {"recall@20": round(v[0] / v[2], 3), "recall@60": round(v[1] / v[2], 3), "precision@20": round(v[0] / (20 * v[3]), 3)} for n, v in res.items()}
print("\nOVERALL:", summary)
json.dump({"queries": rows, "overall": summary, "note": "relevant = silver-oracle hands-on for the query's skill group; grouping is the author's judgment"},
          open(os.path.join(HERE, "semantic_results.json"), "w"), indent=2)
