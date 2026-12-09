# Design decisions

Each entry: choice, alternatives rejected, reason, trade-off. Updated as we build; measured evidence is added once available. Mirrors the "Design decisions" section of the study guide.

| Decision | Choice | Why | Rejected |
|---|---|---|---|
| Agent control | Explicit state machine; LLM picks next action from a fixed set, code validates | Adaptive yet testable, with capped steps and spend | Fixed prompt chain; free-form ReAct loop |
| LLM vs code | LLM: brief parsing, query revision, rationales. Code: verdicts, ranking, approval gates, stopping | Correctness and auditability must not depend on sampling | LLM-only ranking |
| Applied AI | Embeddings + BM25 retrieval, trained evidence classifier | Judges skills in work context; cheap, deterministic, measurable vs keyword baseline | Keywords only; LLM on every profile |
| Evidence | Verdicts cite an exact span; code verifies it exists in the source | Catches unsupported claims; gives evidence-accuracy metric | Free-text justification |
| Prompt injection | Profile text is data; ranking uses a whitelist of job-relevant fields | Structural defence over prompt wording | "Ignore malicious text" instructions |
| Interfaces | One core service behind FastAPI and MCP; SQLite state | One code path, persistent state, idempotency keys | In-memory state; Postgres |
| Models | OpenAI-compatible client via env vars, response cache | Meets spec; reproducible, cheap evaluation | Vendor-specific SDK |
| Evaluation | Hand labels from a written rubric, one third held out | Prevents tuning to the test set | LLM-generated labels |
| Data | Seeded generator planting known defects | Reproducible, ground truth for tests | Fully LLM-generated data |

## Added during the build

| Decision | Choice | Why | Rejected |
|---|---|---|---|
| Dependencies | Standard library only (HTTP, MCP, classifier, BM25) | Runs in minutes on any machine; reviewers have nothing to install or break | FastAPI, official MCP SDK, scikit-learn (drop-in later; handlers and tools are thin) |
| Verdict rule | met only with a hands-on sentence, recent job, verbatim quote | Separates real depth from keyword claims; every verdict is checkable | Skills list as proof |
| Staleness | Last hands-on use older than 5 years is unknown | A recruiter would call it, not reject it | Treating stale as not met (unfair) or met (wrong) |
| Adjacent skills | Widen the search with them, never count them as proof | Reaches hidden candidates without inflating verdicts | Counting RabbitMQ as Kafka |
| Search adaptation | Fixed action set (relax filters, widen, reorder), code validates any LLM suggestion | Adaptive but bounded and testable | Letting the LLM issue arbitrary tool calls |
| Hard briefs | Compare scenarios hypothetically; never change a must-have without approval | Honest about trade-offs while keeping the human in control | Silently relaxing requirements to fill a list |
| Feedback | Session rules (exclusions, weights), not model updates | Reversible, explainable, no hidden drift | Online learning from a few clicks |
| Evaluation oracle | Silver standard from generator truth until human labels exist | Allows measurement now; clearly labelled as not human judgement | Claiming results against labels that do not exist yet |
| Caching | Cache skill detection and classifier scores | Measured: median latency 245 ms to 11 ms on B3, results unchanged | Re-computing per round |
| Model provider | Gemini free tier via its OpenAI-compatible endpoint, with failover to backup models | Free, no card, strong quality. Quota is about 20 requests per model per day, so failover keeps runs alive | Cerebras (account needed billing), a single model (one 429 ends the run) |
| LLM output handling | Strict prompt plus a normalising layer; unverifiable skills become unknowns, not must-haves | A real reply used `names` instead of `any_of` and free-text skills the assessor cannot check | Trusting the model's JSON as is |
| Clarification gate | Block a run only when no checkable skill was understood; show other questions as optional | The real model asks useful but optional questions even on a clear brief | Blocking on any question |
| LLM strategy advice | Model sees only counts and action names, never profile text; code validates the choice | Adaptive ordering without letting profile content steer it | Passing profile text to the model |
| Logging | stdlib `logging`; one INFO line per request (request id, session id, status, ms), DEBUG for each step, WARNING on 4xx, traceback and 500 on unexpected errors; every line names `file:line function()`; stderr only | Lets an operator follow one request through the code and match a client error to its log line by request id; stderr keeps MCP stdout clean | A logging library or JSON log format (nothing to aggregate them yet); logging inside the per-sentence evidence loop (too noisy, the per-candidate line carries the verdicts) |
