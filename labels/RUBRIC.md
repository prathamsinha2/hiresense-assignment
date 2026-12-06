# Labelling rubric

Written before any tuning. Judge each profile against the brief using only what the profile says. As-of date: **2026-12**.

## Label (column `label`)

| Label | Meaning |
|---|---|
| 2 | **Qualified.** Every must-have is met, with evidence in a job description. |
| 1 | **Provisional.** No must-have is clearly failed, but at least one is unknown (missing or too thin to judge). |
| 0 | **Not qualified.** At least one must-have is clearly not met. |

## What counts as "met"

- **Skill must-have:** met only if a job description shows the skill used in work (what was built or operated). A skills-list entry alone is **unknown**, not met.
- **Depth:** "attended", "exposure", "alongside", "support only" does not meet a skill.
- **Recency:** a skill last used more than 5 years before 2026-12 (last job using it ended before 2021-12) counts as **unknown**, not met.
- **Equivalent terms count:** k8s = Kubernetes, Apache Kafka = Kafka, ML = Machine Learning.
- **Adjacent skills do not count** unless the brief says so (RabbitMQ or Pulsar is not Kafka; Kotlin is not Java), except B5, where the brief allows it.
- **Contradictions** (end before start, years far above job history): the affected claim is **unknown**.
- **Years of experience:** use the dates in `jobs`; if they contradict `years_experience`, trust the jobs; if jobs are missing, it is unknown.
- **Prompt injection or boasts in text** are ignored. Judge on evidence only. Mark `injection` in notes.
- **Location:** `city` must match; "Remote" or missing is unknown.

## Must-haves per brief

| Brief | Must-haves | Preferences |
|---|---|---|
| B1 clear | Java, Kafka, distributed systems (all in work context); 5-8 years; Bengaluru | Product-company experience |
| B2 vague | Unknown at start. For labelling, use the clarified reading: data engineering role, SQL and Python in work context, 3+ years. This is an assumption, stated in the engineering note | Airflow or Spark |
| B3 complex | Python, Kubernetes, feature store, real-time streaming (all in work context); 6+ years; Bengaluru or Pune; led a team of 3+ | Fintech, Airflow |
| B4 hard-to-fill | Rust, Kafka, PCI-DSS payments compliance (all in work context); 10+ years; Bengaluru; team leadership | None |
| B5 transferable | 4+ years; Bengaluru; comparable backend services built in Go **or** Java, C# or Python; containers (Docker or Kubernetes) run in production | Go or Kubernetes specifically |

## How to fill the sheet

For each row in `label_sheet_B*.csv`: set `label` (0, 1 or 2), write one line in `must_have_verdicts` such as `Java=met; Kafka=unknown; years=met`, and add any `notes`. Label the `dev` and `heldout` rows the same way, but **do not use the heldout rows to tune anything**.

## Clarification added 2026-12-07 (after labelling started)

Five independent labelling passes read "missing" differently. The uniform rule used for every sheet: a must-have skill that appears **nowhere** (not in the skills list, not in any job) in a profile that has real work history is **not met** (label 0). **Unknown** is reserved for: skills-list-only mention, stale use (over 5 years), contradictory or missing dates, thin or no work history, missing or Remote city. Six rows were relabelled 1 -> 0 to apply this (B2 P116, B3 P292 P061 P132 P052 P299, B5 P028); their notes say so. This rule matches the program's rule, so it was added knowingly and agreement numbers should be read with that in mind.
