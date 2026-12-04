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
