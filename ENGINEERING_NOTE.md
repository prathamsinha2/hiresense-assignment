# Engineering note

Agentic shortlist service for HireSense. Python 3.9+, standard library only (no install step). AI coding tool used: Claude Code (Anthropic) wrote most of the code under my direction; I reviewed the design decisions in `DECISIONS.md` and can explain and change any of it.

## 1. Architecture

```
 recruiter / test script                    independent MCP client
        |  HTTP (hiresense/api.py)                 |  JSON-RPC stdio (hiresense/mcp_server.py)
        v                                          v
   +------------------------------ Service (service.py) -------------------------------+
   |  approval gates | idempotency | state machine | traces                              |
   +--------+-----------------+---------------------+------------------+----------------+
            |                 |                     |                  |
      brief.py           agent.py              assess.py           store.py (SQLite)
   LLM parse -> rules   search/relax/widen/    verdicts +           sessions, traces,
   fallback             reorder, stop rules    exact quotes         LLM cache, idempotency
                            |                     |
                        search.py (BM25)     evidence.py (trained classifier)
                        sanitize.py (injection) normalize.py (skill vocabulary)
```

## 2. State design

One session row in SQLite holds JSON state: `brief_text`, `requirements` (must-haves, preferences, inferred, unknowns, questions), `status`, `pending_changes`, `shortlist`, session `excluded` ids and `weights`. Status moves `needs_clarification -> ready -> shortlist_ready -> approved|rejected -> saved`. Every action also writes a trace row. State survives restarts (tested), so a recruiter can come back between actions.

## 3. What the LLM decides and what code decides

| LLM (optional, bounded) | Code (always) |
|---|---|
| Parse a brief into structured requirements | Every met / not met / unknown verdict |
| Suggest the next search strategy (validated, ignored if invalid) | Ranking, shortlist size, stopping rules |
| | Approval gates, budgets, idempotency, injection removal |

If there is no key, or the model returns junk, the rules parser and the deterministic policy take over (tested). Budgets: `MAX_LLM_CALLS`, `MAX_TOKENS`, `MAX_AGENT_STEPS`. Traces record actions, inputs, outputs, decisions, tokens, cost and seconds, never reasoning text.

## 4. Applied AI component: evidence classifier

- **Problem:** given a sentence that mentions a skill, does it show hands-on use (1) or only exposure, proximity or a claim (0)? This is what separates "built Kafka pipelines" from "worked alongside the Kafka team".
- **Representation:** the skill mention is masked to `<S>`, then unigrams, bigrams and two cue features (action verbs, exposure words). Model: logistic regression, SGD, L2, pure Python. Weights in `models/evidence.json`.
- **Baseline:** any mention of the skill counts as evidence.
- **Why not LLM-only:** an LLM call per sentence per candidate is slow and costly at scale, varies between runs, and can be prompt-injected. The classifier needs no network call, is deterministic and is testable. The LLM is kept for language-level work only.
- **Evaluation:** trained on hand-written templates; evaluated on a final held-out set written after the features were frozen, and used once.

| Set | Baseline accuracy | Classifier accuracy | Classifier precision / recall |
|---|---|---|---|
| Final held-out (n=64) | 0.5 | 0.812 | 0.727 / 1.0 |

Honest reading: the classifier clearly beats keyword presence, but 81% is not high. Its mistakes are false positives on exposure phrasing it has not seen (for example "Sent weekly updates about X"). The assess step still limits damage, because a skill is `met` only with recent dates and a quote that exists verbatim in the profile.

Note: the first version scored recall 0.333 on unseen phrasings ({"precision": 0.667, "recall": 0.333, "f1": 0.444, "accuracy": 0.583, "n": 48}) because it only learned the training words. Adding cue features fixed that. The cue lists were written after seeing those dev sentences, so the dev numbers are optimistic; only the final held-out number above is clean.

## 5. Evaluation

Scored against a **silver oracle** built from the generator's ground truth (`data/truth.json`), not against human labels. Human labels (`labels/`) are not filled yet, and `eval/run_eval.py` reports agreement with them automatically once they are (dev and held-out separately).

Conditions: 20 runs per brief, offline, no network, no LLM calls, macOS-27.2-arm64-arm-64bit, python 3.9.6, single process, warm index. Medians are for a warm process (caches filled); first-run (cold) time is in `eval/results.json`. Model calls, tokens and cost are 0 for both systems here because the run is offline; I did **not** measure an LLM-judge baseline, so I make no claim about the 50% cost target. The measured efficiency gain is compute: see section 7.

| Brief | System | P@5 | Recall@5 | NDCG@5 | Unqualified in shortlist | Evidence acc. | Median ms | P95 ms |
|---|---|---|---|---|---|---|---|---|
| B1 | baseline | 0.8 | 0.8 | 0.869 | 1 | 0.88 | 0.5 | 0.6 |
| B1 | improved | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 1.4 | 1.4 |
| B2 | baseline | 0.6 | 1.0 | 0.712 | 2 | 0.875 | 0.5 | 0.5 |
| B2 | improved | 1.0 | 1.0 | 1.0 | 0 | 0.972 | 4.6 | 4.8 |
| B3 | baseline | 1.0 | 1.0 | 1.0 | 0 | 0.896 | 0.6 | 0.6 |
| B3 | improved | 1.0 | 1.0 | 1.0 | 0 | 0.906 | 10.7 | 10.9 |
| B4 | baseline | 0.0 | n/a | 1.0 | 1 | 0.903 | 0.5 | 0.5 |
| B4 | improved | n/a | n/a | 1.0 | 0 | 1.0 | 7.5 | 7.6 |
| B5 | baseline | 1.0 | 1.0 | 1.0 | 0 | 0.917 | 0.6 | 0.6 |
| B5 | improved | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 5.2 | 5.4 |

Reading it: the improved system never puts an unqualified person in a shortlist; the baseline does on B1, B2 and B4 (on B4 it shortlists someone when nobody truly qualifies). Where both are perfect (B3, B5) the briefs are easy for keywords; the gain there is evidence accuracy (B3 0.896 vs 0.906, B5 0.917 vs 1.0). The baseline is faster in absolute terms (0.5 ms vs 1-11 ms); both are negligible next to an LLM call. All numbers use the same synthetic data the system was developed on, so treat them as optimistic until the held-out human labels are scored.

## 6. One failure, explained

**Error:** on B1 the agent returned 4 qualified candidates; the oracle had 6. Two people with clearly strong profiles (P055, P091) were rated `unknown` for "distributed systems".
**Cause:** their evidence was "Led design of a horizontally scalable service across regions". That sentence never uses the phrase "distributed systems", and skill detection was a lexical alias match, so the sentence was never linked to the skill.
**Fix:** added concept aliases (horizontally scalable, replication, failover, across regions, sharding) to the skill vocabulary.
**Measured impact on B1 (improved system):** recall@5 0.8 -> 1.0, NDCG@5 0.869 -> 1.0, evidence accuracy 0.938 -> 1.0. Side effect: with 5+ qualified found immediately, the agent stops after one search instead of four rounds.
**Caveat:** the fix was found on this dataset, so it may not generalise; a hand-curated alias list will always miss paraphrases. A semantic (embedding) link between sentence and skill is the real fix and is listed under future work.

## 7. Efficiency measured

Caching skill detection and classifier scores cut the improved system's median latency from about 245 ms to about 11 ms on B3 (about 20x, same results, same tests). This is compute, not LLM cost.

## 8. Feedback is not learning

Recruiter feedback (`exclude` a person, `prefer` a signal) changes **session rules** (an exclusion list and signal weights) and the shortlist is recomputed from the same candidates. No model parameters change, nothing carries to other sessions, and removing the feedback restores the old ranking. Model learning would update parameters (for example retrain the classifier or a ranker on accumulated approvals and rejections) and change behaviour for future briefs. Feedback here is a per-session control, which is the safer choice for a prototype: it is explainable and reversible.

## 9. Safety and reliability

- Human control: a must-have changes only after approval; saving needs an approved shortlist (HTTP 403 and MCP error otherwise). Both tested.
- Prompt injection: instruction-like sentences are stripped before indexing; ranking sees a whitelist of job fields (never name or id); flagged profiles are marked in the shortlist. A planted injection never improved a rank (tested).
- Missing data is unknown, not failed. Contradictory dates and years, stale skills (older than 5 years) and skills-list-only claims are `unknown`.
- Evidence must be a verbatim quote; the agent asserts this on every verdict.
- Duplicate requests with an Idempotency-Key return the first response. Malformed model output retries once, then falls back.

## 10. Limitations

- Data is synthetic and template-generated, so language is far cleaner and more uniform than real resumes; high scores here do not predict real-world accuracy. The classifier was trained on hand-written templates that resemble the generator's style.
- The oracle shares assumptions with the system (same vocabulary, same recency rule); human labels will be the real test.
- The "product company" preference is a name heuristic (company names containing services/consulting/outsourcing/solutions), which real data would break.
- The LLM path was tested with a stubbed model only (valid, malformed and wrong-schema replies), not against a real model, because no API key was available.
- BM25 plus aliases only; there is no embedding retrieval, so synonyms outside the vocabulary are missed.

## 11. Design for 10M profiles and 1,000 concurrent users

- **Retrieval:** pre-compute per-profile skill-evidence features offline (the classifier is cheap, so batch it once, refresh on profile change) and store them next to the profile. Serve candidate generation from a search engine (OpenSearch or Elasticsearch) with BM25 plus a vector index (HNSW) over profile embeddings; keep the structured filters (city, years) in the index. Target: top 200-500 candidates per query in tens of milliseconds.
- **Assessment:** only the top few hundred candidates are assessed per request, from the pre-computed features; the quote check reads the profile text from a key-value store. Per-request work is constant, independent of corpus size.
- **State and traces:** Postgres for sessions and approvals (row-level locking, idempotency keys as a unique constraint), traces to an append-only log or columnar store, and the LLM cache in Redis.
- **Concurrency:** stateless API workers behind a load balancer; the only slow dependency is the LLM, so put it behind a queue with per-tenant rate limits and the existing hard per-session budgets. At 1,000 concurrent sessions with about 2 LLM calls each, that is well within a batched, rate-limited pool, and most requests need no LLM call at all.
- **Cost and quality:** cache brief parses by normalised text; re-train the classifier on approved and rejected shortlists in a scheduled job with a held-out evaluation gate, so learning is deliberate and reviewable.
- **Risks:** index freshness, PII handling and bias auditing (rank only on job-relevant fields, as enforced here), and per-tenant data isolation.

## 12. How to run

See `README.md`. One command for tests: `./run_tests.sh`.
