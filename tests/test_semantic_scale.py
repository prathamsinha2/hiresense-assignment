import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from hiresense.agent import Agent  # noqa: E402
from hiresense.brief import parse_rules  # noqa: E402
from hiresense.embed import DenseIndex, EmbedError, Embedder, rrf  # noqa: E402
from hiresense.search import Index  # noqa: E402

IDX = Index.from_file(os.path.join(ROOT, "data", "profiles.json"))


class FakeSettings:
    api_key = ""
    base_url = "http://invalid"


class FakeEmbedder:
    """Deterministic bag-of-letters vectors: no network, enough to test plumbing."""
    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 26
            for ch in t.lower():
                if "a" <= ch <= "z":
                    v[ord(ch) - 97] += 1
            n = sum(x * x for x in v) ** 0.5 or 1
            out.append([x / n for x in v])
        return out


class BrokenDense:
    def search(self, *a, **k):
        raise EmbedError("down")


class TestInvertedIndex(unittest.TestCase):
    def test_identical_to_linear_scan(self):
        queries = [["Java", "Kafka"], ["Python", "SQL"], ["Go"], ["streaming pipelines"], ["Kubernetes", "Docker"]]
        filters = [{}, {"city": "Bengaluru"}, {"min_years": 3, "max_years": 8}, {"city": "Pune", "min_years": 2}]
        for q in queries:
            for f in filters:
                for k in (5, 20, 60):
                    self.assertEqual(IDX.search(q, k=k, **f), IDX.search_scan(q, k=k, **f), (q, f, k))

    def test_exclude_respected(self):
        top = IDX.search(["Python"], k=3)[0]["id"]
        self.assertNotIn(top, [h["id"] for h in IDX.search(["Python"], k=60, exclude={top})])


class TestHybrid(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        a = [{"id": "x"}, {"id": "y"}, {"id": "z"}]
        b = [{"id": "y"}, {"id": "w"}]
        self.assertEqual(rrf([a, b])[0]["id"], "y")  # in both lists, so first

    def test_dense_search_respects_allowed_and_exclude(self):
        d = DenseIndex(IDX, FakeEmbedder())
        ids = list(IDX.profiles)[:10]
        got = d.search("python backend", k=60, allowed=set(ids), exclude={ids[0]})
        self.assertTrue(all(h["id"] in ids[1:] for h in got))

    def test_agent_hybrid_runs_and_keeps_evidence_rule(self):
        req = parse_rules("Senior backend engineer in Bengaluru, 5-8 years, strong Java and Kafka")
        ag = Agent(IDX, dense=DenseIndex(IDX, FakeEmbedder()), query_text="java kafka backend")
        res = ag.run(req)
        self.assertTrue(ag.hybrid_used)
        for r in res["shortlist"]:  # every shortlisted skill verdict still has a verbatim quote
            for v in r["verdicts"]:
                if v["requirement"]["kind"] == "skill":
                    self.assertIn("quote", v.get("evidence") or {})

    def test_agent_falls_back_to_bm25_when_embeddings_fail(self):
        req = parse_rules("Senior backend engineer in Bengaluru, 5-8 years, strong Java and Kafka")
        plain = Agent(IDX).run(req)
        ag = Agent(IDX, dense=BrokenDense(), query_text="java kafka")
        res = ag.run(req)
        self.assertTrue(ag.hybrid_failed and not ag.hybrid_used)
        self.assertEqual([r["id"] for r in res["shortlist"]], [r["id"] for r in plain["shortlist"]])

    def test_embedder_offline_cache_and_error(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.json")
            e = Embedder(FakeSettings(), cache_path=path)
            with self.assertRaises(EmbedError):  # no key and nothing cached
                e.embed(["hello"])
            e.cache[e._k("hello")] = [1.0] + [0.0] * 255
            self.assertEqual(len(e.embed(["hello"])[0]), 256)  # served from cache without a key


if __name__ == "__main__":
    unittest.main()
