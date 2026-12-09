# Engineering note

Agentic shortlist service for HireSense. Python 3.9+, standard library only (no install step). AI coding tool used: Claude Code (Anthropic) wrote most of the code under my direction; I reviewed the design decisions in `DECISIONS.md` and can explain and change any of it.

## 1. Architecture

![Architecture diagram](docs/architecture.svg)

Text version:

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

| LLM (optional, bounded, validated) | Code (always) |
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

### Classifier v2 (retrained, cross-validated, ablated)

What changed: 24 more training templates in different wording (including hard negatives that contain action verbs, such as "wrote documentation about X"), and a third cue feature for non-engineering activity (slides, invoices, procurement, meetups, reporting). Evaluation uses template-grouped 5-fold cross-validation (whole templates held out, because ordinary cross-validation leaks: the same template appears in train and test folds and scored a meaningless 1.0), plus fresh held-out sets written before each change.

| Check | Result |
|---|---|
| Template-grouped CV, before the non-work cue | 0.75 (no cues 0.732, no bigrams 0.803, unigrams only 0.732) |
| Template-grouped CV, with the non-work cue | 0.894 (optimistic: the cue words were shaped by the training templates) |
| **V4 held-out, written after the cue was frozen, used once** | **old model 0.792, new model 0.833, mention-only baseline 0.500 (n=72)** |
| V3 (its words overlap the cue lexicon, so not clean for it) | 0.750 before, 0.833 after |
| V2 (looked at before retraining, not clean) | 0.750 before, 0.917 after |
| Real sentences in the generated profiles (n=2,218) | recall 0.95 (mention-only 0.989: those sentences are almost all hands-on, so a classifier can only lose here) |

Honest reading: on the one clean set the gain is 4 points (about 3 sentences of 72), so it is small. The measured result of the ablation is that bigrams do not help; they were kept because dropping them gave no gain once the new cue was in. Generated-profile recall dropped because sentences like "Worked with X in day-to-day delivery" now score below 0.5; training on the generator's own wording would fix that but would leak the test, so it was not done. End-to-end results (unqualified shortlisted, NDCG, label agreement) did not change.

## 5. Evaluation

Two references are used. The table below scores against a **silver oracle** built from the generator's ground truth (`data/truth.json`). Section 5a scores against **labels** (`labels/`).

## 5a. Agreement with labels (150 profiles, 30 per brief, 20 dev and 10 held out)

**Disclosure: these labels were not written by a human.** Five independent Claude subagents (one per brief) labelled the sheets using only `labels/RUBRIC.md`, the brief and the profiles. They were not shown the generator's answer key or the project code. One rule was clarified after labelling began (a skill absent from a real work history is *not met*; six rows were relabelled 1 to 0). That clarification matches the program's own rule, so agreement is optimistic. See `labels/LABELLING_PROVENANCE.md`.

Share of profiles where the program's class (qualified / provisional / failed) equals the label:

| Brief | Dev baseline | Dev improved | Held-out baseline | Held-out improved |
|---|---|---|---|---|
| B1 | 0.95 | 1.00 | 0.90 | 0.90 |
| B2 | 0.85 | 0.95 | 1.00 | 1.00 |
| B3 | 0.85 | 0.90 | 0.90 | 1.00 |
| B4 | 0.95 | 1.00 | 1.00 | 1.00 |
| B5 | 0.60 | 0.65 | 0.80 | 0.80 |
| **All (n=100 dev, n=50 held out)** | **0.84** | **0.90** | **0.92** | **0.94** |

Reading it honestly: the improved system is better than the baseline on dev (0.90 vs 0.84) and only slightly on held out (0.94 vs 0.92, which is 1 profile in 50, within noise). Most profiles are easy 0s (wrong city), which inflates both. The 13 disagreements fall in two groups, both pre-existing limitations, not tuned away:
- **B5 (9 rows):** the rules parser reads "No Go needed if ... Java, C# or Python" as Java/Python/C# only (Go is dropped) and reads containers as Docker only (not Docker or Kubernetes). A Go-and-Docker engineer such as P159 is therefore failed, but the rubric accepts them. This is the known any-of miss from section 5b; the real model misses it too.
- **Remote or missing city (4 rows: B1 P156, B5 P167 P058 P177):** the search applies city as a hard filter, so a "Remote" profile is dropped before it can be shown as provisional with city unknown. The verdict logic itself calls Remote unknown; the filter is stricter than the verdict. Fix: treat Remote as missing in the search filter.

Conditions: 20 runs per brief, offline, no network, no LLM calls, macOS-27.2-arm64-arm-64bit, python 3.9.6, single process, warm index. Medians are for a warm process (caches filled); first-run (cold) time is in `eval/results.json`. Model calls, tokens and cost are 0 for both systems in this table because it is an offline run. I did **not** measure an LLM-judge baseline (the free tier allows about 20 calls a day per model, far too few to judge every candidate), so I make no claim about the 50% cost target. What can be said: this design needs 1-4 model calls per brief, while an LLM judge would need on the order of one call per candidate assessed (60+ per brief); that is arithmetic, not a measurement. The measured efficiency gain is compute: see section 7.

| Brief | System | P@5 | Recall@5 | NDCG@5 | Unqualified in shortlist | Evidence acc. | Median ms | P95 ms |
|---|---|---|---|---|---|---|---|---|
| B1 | baseline | 0.8 | 0.8 | 0.869 | 1 | 0.88 | 0.5 | 0.5 |
| B1 | improved | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 1.4 | 1.5 |
| B2 | baseline | 0.6 | 1.0 | 0.712 | 2 | 0.896 | 0.5 | 0.5 |
| B2 | improved | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 4.7 | 4.9 |
| B3 | baseline | 1.0 | 1.0 | 1.0 | 0 | 0.896 | 0.7 | 0.7 |
| B3 | improved | 1.0 | 1.0 | 1.0 | 0 | 0.906 | 10.9 | 11.0 |
| B4 | baseline | 0.0 | n/a | 1.0 | 1 | 0.903 | 0.5 | 0.6 |
| B4 | improved | n/a | n/a | 1.0 | 0 | 1.0 | 7.7 | 7.8 |
| B5 | baseline | 0.8 | 0.8 | 0.869 | 1 | 0.879 | 0.8 | 0.8 |
| B5 | improved | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 6.1 | 6.3 |

Reading it: the improved system never puts an unqualified person in a shortlist; the baseline does on B1, B2, B4 and B5 (on B4 it shortlists someone when nobody truly qualifies). B3 is easy for keywords; the gain there is evidence accuracy (0.896 vs 0.906). Evidence accuracy is 0.88-0.90 for the baseline and 0.91-1.0 for the improved system. The baseline is faster in absolute terms (0.5 ms vs 1-11 ms); both are negligible next to an LLM call. Median and P95 are over 20 runs per brief, offline, single process, warm index, python 3.9.6 on macOS arm64, no LLM calls, tokens and cost 0. All numbers use the synthetic data the system was developed on, so treat them as optimistic. This table was regenerated after the fixes in section 5a-3.

## 5a-2. Fresh held-out set (50 new profiles, run once)

Built after the code was frozen (git tag `frozen-before-holdout`): 300 new profiles from a new seed (2027), 10 per brief sampled by keyword overlap independent of the agent. **Labelled by five fresh Claude subagents, not a human**, using the same rubric. The system was never tuned on these profiles and was run on them exactly once (`eval/run_holdout.py`, which refuses to run until all labels exist).

| Brief | Baseline | Improved |
|---|---|---|
| B1 | 1.00 | 1.00 |
| B2 | 1.00 | 0.80 |
| B3 | 1.00 | 1.00 |
| B4 | 1.00 | 1.00 |
| B5 | 0.60 | 0.70 |
| **All (n=50)** | **0.92** | **0.90** |

**The improved system did not beat the baseline here** (0.90 vs 0.92; a 1-profile difference, so no real difference). Most of these 50 are easy 0s (wrong city), which both systems get right. The 5 misses, and what they are:
- **B2 P221, P246 (real):** the labeller counted "designed relational schemas and optimised slow queries" as SQL use. The program only recognises the word SQL, so it says unknown. Same kind of gap as the distributed-systems aliases fixed earlier; not fixed here because the set is held out.
- **B5 P003 (real):** the rules parser drops Go from "Go, or Java, C# or Python" (known parser miss, section 5b).
- **B5 P269, P002 (measurement artifact):** the program found 27 qualified people for B5 and shortlists only the top 5. The harness scored qualified people outside the top 5 as "failed". Excluding this artifact the improved score is 47/50 = 0.94. This harness flaw also lowered the earlier B5 numbers in 5a. I did not change the harness before reporting the frozen number above; the corrected figure is post-hoc.

**Fix applied after the run (post-hoc, so this set is no longer a clean held-out test):** SQL concept aliases ("relational schemas", "relational database", "slow queries") in `normalize.py`, plus a test. Re-running the same 50 profiles: B2 0.80 to 1.00, overall improved 0.90 to 0.94 (baseline 0.92). Dev-set agreement, the silver-oracle shortlist violations (0) and all 65 tests were unchanged. The remaining misses are the Go parser miss and the top-5 scoring artifact above.

Take-away: on this small, mostly easy set the improved system is about as good as the baseline on class agreement. Its benefits show elsewhere: it never shortlists an unqualified person (section 5), and it gives exact quotes and uncertainty notes, which the baseline cannot.

## 5a-3. Fixes made after seeing the label results, and the numbers after them

Two fixes, both prompted by the label results above, so every number in this section is **post-hoc and optimistic** (the held-out sets were looked at before fixing):
1. **B5 parsing (`brief.py`):** a skill ruled out as "not needed" because alternatives are accepted (Go) now joins the accepted alternatives, and "containers" now means Docker **or** Kubernetes. Only B5 changed; B1 to B4 parse identically (checked). Two tests added.
2. **Scoring bug (`agent.py`, `eval/run_eval.py`):** the evaluation counted qualified people outside the top 5 (and provisional outside the top 10) as failed. The agent now also returns the class of every candidate it assessed, and the evaluation scores all of them.

Results after both fixes (SQL aliases from 5a-2 included), share of profiles where the program's class equals the label:

| Set | Baseline | Improved |
|---|---|---|
| 150 labelled profiles, dev rows (n=100) | 0.85 | 0.93 |
| 150 labelled profiles, held-out rows (n=50) | 0.96 | 0.98 |
| Fresh 50 profiles (5a-2) | 0.96 | 1.00 |

Silver-oracle results are unchanged: 0 unqualified people shortlisted, NDCG@5 1.0 on all five briefs. Tests: 67 pass. The dev-row gain (0.85 to 0.93) is the most meaningful comparison; the held-out gains are 1 to 2 profiles and are not evidence of a real difference. Remaining known limits are the ones in section 10.

## 5d. Cost and quality against an "LLM judges every candidate" baseline (real model, measured)

`eval/llm_judge_baseline.py` asks the real model (Gemini free tier) to classify one candidate per call with the same rubric wording, on 20 labelled dev profiles (12 from B1, 8 from B5), and compares the labels:

| System | Agreement with labels (n=20) | LLM calls per candidate | Tokens per candidate |
|---|---|---|---|
| LLM judges every candidate | 0.75 | 1 | 421 (median 2.0 s per call) |
| Hybrid (this system) | 0.90 | 0 | 0 |

Scaling (an **estimate**, not a measurement): the agent assessed 41 to 102 candidates per brief, so judging each with the model would cost about 17,000 to 43,000 tokens per brief (166,000 for all five). The hybrid system's real-model run used 6,295 tokens in total for all five briefs (16 calls: brief parsing and planning). That is roughly 96% fewer tokens, well past the 50% stretch goal, with higher agreement. Limits: n=20 is small; the judge prompt was not tuned; the AI-drafted labels are shared by both systems; a smarter LLM-only design (judge only the top 20 BM25 hits) would cost about 8,400 tokens per brief, still about 4 to 5 times the hybrid's; free-tier dollar cost is 0 for both.

## 5e. Semantic reranker (tried, not adopted)

`hiresense/rerank.py` fuses BM25 with character-trigram TF-IDF cosine by reciprocal rank fusion. `eval/rerank_eval.py` measures recall of silver-oracle relevant candidates (qualified or provisional) in the top 10 and top 20: BM25 0.147 and 0.255, fused 0.118 and 0.235. It does not beat BM25 on this data, so the agent does not use it. A neural embedding model is the production choice; Section 5h measures it.

## 5g. Search at scale: inverted index with precomputed term weights (measured)

The first version scanned every profile for every query. `Index.search` now uses an inverted index (term to postings) whose entries hold each term's full BM25 contribution, computed once at build time, and applies the city and years filters only to the best-scoring candidates. `Index.search_scan` is kept as the reference, and a test asserts both return identical results (120 query, filter and k combinations, 0 differences). `eval/scale_bench.py` clones the 300 profiles up to N synthetic ones and times five queries (median per query):

| Profiles | Linear scan | Inverted index | Speedup |
|---|---|---|---|
| 300 | 0.3 ms | 0.2 ms | 1.5x |
| 10,000 | 11.3 ms | 2.1 ms | 5.3x |
| 100,000 | 293 ms | 110 ms | 2.7x |
| 300,000 | 1,212 ms | 597 ms | 2.0x |

Honest reading: the gain is real but modest at large N, because skills such as Python or SQL appear in a large share of profiles, so their posting lists are long and most documents still get scored. Pure Python reaches about 100 ms per query at 100,000 profiles. Past that the answer is not a cleverer Python loop but sharding the index across workers, top-k pruning (WAND or MaxScore) and a real engine (Section 11). The benchmark clones the same text, so it tests latency scaling, not diversity.

## 5h. Hybrid retrieval with embeddings (measured, opt-in)

BM25 matches words, so "message broker experience" does not find a profile that says Kafka. `hiresense/embed.py` adds dense retrieval: the same sanitised, whitelisted profile text is embedded with `gemini-embedding-001` through the endpoint's `/embeddings` route (stdlib urllib, 256 dimensions, cached on disk in `data/embeddings_cache.json`, so reviewers need no key to reuse it). Results from BM25 and from cosine search are merged with reciprocal rank fusion. `eval/semantic_eval.py` runs 12 plain-language queries that never name the skill, such as "putting machine learning models into production". A profile is relevant if the hidden ground truth (silver oracle) says the skill was used hands-on and recently, for any skill in the query's group. The grouping is my judgment, not a human label.

| Retrieval | Precision@20 | Recall@20 | Recall@60 |
|---|---|---|---|
| BM25 | 0.571 | 0.183 | 0.460 |
| Dense | 0.688 | 0.221 | 0.499 |
| Hybrid (RRF) | 0.713 | 0.229 | 0.505 |

Dense wins on meaning-heavy queries (machine learning in production: precision 0.68 against 0.40 for BM25; distributed systems from a description: 0.14 against 0.0) and loses on a few where wording matches closely, which is why the fused list is best overall. Recall@20 is capped because some relevant sets exceed 20, so precision@20 is the fairer number.

Limits, stated plainly. On the five real briefs the shortlists are identical with and without embeddings, because the qualified candidates are decided by quoted evidence and BM25 already reaches them in this small corpus. The corpus is synthetic and templated (169 distinct sentences), so these numbers show the mechanism, not production gains. The search is exact (every vector scored); at millions of profiles it moves to an approximate index (HNSW). Embeddings only widen who is assessed, so they cannot invent evidence, and any embedding failure falls back to BM25. It is off by default; set `SEMANTIC_SEARCH=1` to enable it.

## 5f. LLM planner on the real model

The agent has a fourth action, `EXPAND_TERMS`, available only when a model advisor is present. The planner sees only counts of met / unknown / not-met per requirement and the action names (never profile text), then may pick the next action and propose up to four extra search words. Code validates the action and each word (letters, digits, up to three words; anything else is dropped); the words only widen retrieval, and evidence is still judged by code. Real run (`outputs/real_llm/`): B2 planner added "pandas, numpy, pyspark, django", B3 "Feature Store, Feast, Hopsworks, ML Feature Store", B4 "PCI, PCI DSS compliance, PCI-DSS security, payment card industry"; the run used 16 model calls and 6,295 tokens, with model failover on quota errors and two safe rules fallbacks (B1 timeout, B3 invalid JSON). The offline default policy is unchanged, so offline results do not depend on a model.

## 5b. Real-model run (Gemini, free tier)

Brief understanding was scored against the must-haves written in `labels/RUBRIC.md` (`eval/llm_parse_eval.py`, model `gemini-3.5-flash`, one run per brief). Cost is $0 because it is a free tier; no price was measured.

| Brief | Rules parser (precision / recall) | LLM parser (precision / recall) | LLM latency | LLM tokens |
|---|---|---|---|---|
| B1 | 1.0 / 1.0 | 1.0 / 1.0 | 5.9 s | 643 |
| B2+answer | 1.0 / 1.0 | 1.0 / 1.0 | 5.9 s | 589 |
| B3 | 0.875 / 1.0 | 1.0 / 1.0 | 9.0 s | 715 |
| B4 | 1.0 / 1.0 | 1.0 / 1.0 | 8.6 s | 616 |
| B5 | 1.0 / 1.0 (was 0.5 / 0.5 before the B5 parser fix) | 0.75 / 0.75 | 10.0 s | 674 |

Totals: 5 model calls, 3,237 tokens, median 8.6 s per brief (max 10.0 s). The LLM columns are from this one run, made before the B5 parser fix; the rules column was recomputed on the final parser. The LLM wins on B3 (the rules parser adds "Machine Learning" as a must-have from the job title). On B5 the model reads "Go, Java, C# or Python" as one any-of group but misses that containers could be Docker or Kubernetes (0.75 / 0.75), while the fixed rules parser now gets both (1.0 / 1.0). On B1, B2 after clarification and B4 both are equal, so the model earns its latency mainly as the more flexible reader of unusual phrasing; the rules parser is the safe fallback.

Full demo on the real model: `outputs/real_llm/` (latest run: 16 calls, 6,295 tokens, about 56 s of model time across all five briefs, including the planner's extra calls; the earlier run before the planner was 13 calls and about 3,600 tokens). With the strategy advisor on, the agent chose its own order of strategies (for example B3 tried relax, reorder, then widen; the offline policy uses relax, widen, reorder). This is genuine adaptation, and the code still validates every suggestion.

**Free-tier reality:** Google's free tier allows about 20 requests per model per day, and I hit it. The client therefore fails over to backup models (`LLM_FALLBACK_MODELS`) on rate limit (429), overload (503) or retired model (404), and only counts successful calls toward the budget. The run above finished on a backup model after the main ones were exhausted. A paid or per-reviewer key avoids this.

### Other providers tried (NVIDIA free endpoint)

Same brief-parsing test, one run per brief, 60 s timeout per call, no fallback models. Raw results: `eval/llm_parse_nvidia_*.json`.

| Model | Result |
|---|---|
| Gemini (main choice) | All 5 briefs parsed by the model; median 8.6 s; 3,237 tokens; precision and recall at or above rules on every brief |
| NVIDIA Nemotron-3-Ultra | All 5 parsed; median 11.0 s; 6,819 tokens (about 2x); B1 recall 0.8 and B5 0.667 / 0.5, so below Gemini |
| NVIDIA Kimi-K3.1-Pro | 4 of 5 briefs timed out at 60 s and fell back to rules |
| NVIDIA Mistral-Large-4 | All 5 timed out at 60 s (it answers a trivial prompt in 1 s, so larger requests probably queue) |
| NVIDIA GLM-5.3-Flash | All 5 timed out at 60 s |

Reading: on this free endpoint only Nemotron was usable, and it was slower and less accurate than Gemini, so Gemini stays the primary. Every timeout fell back to the rules parser without any crash, which is the designed recovery. One run per model is a small sample and free-tier queueing varies by hour, so treat this as indicative.

## 6. Failures, explained

### Failure A (real model): valid answer rejected by my own validator



**Error:** with the real model, B1 ended on the rules fallback after 2 model calls, 23.6 s and 1,559 tokens, even though the model's reply was correct.
**Cause:** the model correctly returned a `product_company` preference (my own prompt asks for it), but my validator did not allow that kind, so it rejected the reply twice. I had written the change with a string replace that silently did not match, and the stubbed tests never used that kind.
**Fix:** allow the kind and add a test using the real reply shape.
**Measured impact on B1:** 2 calls, 23.6 s, 1,559 tokens, rules fallback -> 1 call, 5.9 s, 643 tokens, LLM parse used.

### Failure B (offline): a qualified candidate missed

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
- The oracle shares assumptions with the system (same vocabulary, same recency rule). The labels in section 5a are AI-drafted, not human, so a human review of the held-out rows is still the real test.
- The "product company" preference is a name heuristic (company names containing services/consulting/outsourcing/solutions), which real data would break.
- The real-model path was exercised on one provider (Gemini free tier) and one run per brief, with a small number of calls. Latency (6-15 s per call) and quality will differ on other models.
- BM25 plus aliases; no neural embedding retrieval (a char-trigram reranker was tried and did not help, section 5e), so synonyms outside the vocabulary are missed unless the model planner suggests them.
- Remote or missing city is now kept by the search filter and judged unknown, instead of being dropped.

## 11. Design for 10M profiles and 1,000 concurrent users

- **Retrieval:** pre-compute per-profile skill-evidence features offline (the classifier is cheap, so batch it once, refresh on profile change) and store them next to the profile. Serve candidate generation from a search engine (OpenSearch or Elasticsearch) with BM25 plus a vector index (HNSW) over profile embeddings; keep the structured filters (city, years) in the index. Target: top 200-500 candidates per query in tens of milliseconds.
- **Assessment:** only the top few hundred candidates are assessed per request, from the pre-computed features; the quote check reads the profile text from a key-value store. Per-request work is constant, independent of corpus size.
- **State and traces:** Postgres for sessions and approvals (row-level locking, idempotency keys as a unique constraint), traces to an append-only log or columnar store, and the LLM cache in Redis.
- **Concurrency:** stateless API workers behind a load balancer; the only slow dependency is the LLM, so put it behind a queue with per-tenant rate limits and the existing hard per-session budgets. At 1,000 concurrent sessions with about 2 LLM calls each, that is well within a batched, rate-limited pool, and most requests need no LLM call at all.
- **Cost and quality:** cache brief parses by normalised text; re-train the classifier on approved and rejected shortlists in a scheduled job with a held-out evaluation gate, so learning is deliberate and reviewable.
- **Risks:** index freshness, PII handling and bias auditing (rank only on job-relevant fields, as enforced here), and per-tenant data isolation.

## 12. How to run

See `README.md`. One command for tests: `./run_tests.sh`.
