"""Training and test sentences for the evidence classifier.

Task: given a sentence that mentions a skill, does it show hands-on use of
that skill (1) or only exposure, proximity or an unsupported claim (0)?

The training templates are hand-written and kept separate from the
generator's wording and from the test templates, so the classifier is judged
on phrasing it never saw. Skill names are swapped in from a list.
"""
import random

SKILLS = ["Java", "Kafka", "Kubernetes", "Rust", "Spark", "Python", "Go", "Airflow",
          "distributed systems", "feature store", "PCI-DSS", "Docker", "SQL", "streaming pipelines"]

TRAIN_POS = [
    "Built {s} services used by several product teams",
    "Designed and implemented {s} components in production",
    "Owned the {s} platform and handled on-call for it",
    "Led migration of core workloads to {s}",
    "Operated {s} in production and tuned it for throughput",
    "Wrote {s} code for a high-traffic service",
    "Delivered a {s} based system that reduced costs by 30%",
    "Deployed and maintained {s} across three regions",
    "Developed {s} tooling adopted by the whole organisation",
    "Optimised {s} performance and cut latency in half",
    "Architected a {s} solution handling millions of events",
    "Implemented {s} and mentored two engineers on it",
    "Wrote and maintained {s} jobs for the data team",
    "Scaled {s} to handle ten times the traffic",
    "Configured {s} for several production environments",
    "Automated {s} releases and monitoring",
]
TRAIN_NEG = [
    "Worked alongside the {s} team on release coordination and ticket triage",
    "Attended design reviews related to {s} and wrote documentation",
    "Exposure to {s} through the platform team",
    "Familiar with {s} from online tutorials",
    "Completed a short course on {s}",
    "Handled support tickets for systems that use {s}",
    "Followed runbooks written by others for {s}",
    "Interested in learning {s}",
    "Coordinated meetings between stakeholders and the {s} group",
    "Reviewed status reports about {s} work done by others",
    "Basic awareness of {s} concepts",
    "Occasionally helped colleagues who used {s}",
    "Joined calls where {s} was discussed",
    "Listed as a contact for {s} questions but did not work on it",
    "Wanted to move into {s} work in future",
    "Knowledge of {s} terms and vocabulary",
]
TEST_POS = [
    "Engineered a resilient {s} layer powering checkout",
    "Shipped {s} features end to end for the payments team",
    "Rebuilt the {s} pipeline and improved reliability",
    "Hands-on {s} development for a customer facing product",
    "Introduced {s} to the stack and trained the team to use it",
    "Created and ran {s} workloads at scale",
]
TEST_NEG = [
    "Sat in on {s} planning meetings as an observer",
    "Shadowed the engineers working with {s}",
    "Documentation and ticket handling for the {s} project",
    "Read about {s} while preparing for a certification",
    "Provided administrative support to the {s} programme",
    "Had limited involvement; the {s} work was done by another team",
]


def make(templates, label, rng, per=6):
    out = []
    for t in templates:
        for s in rng.sample(SKILLS, per):
            out.append((s, t.format(s=s), label))
    return out


def train_set(seed=1):
    rng = random.Random(seed)
    return make(TRAIN_POS, 1, rng) + make(TRAIN_NEG, 0, rng)


def test_set(seed=2):
    rng = random.Random(seed)
    return make(TEST_POS, 1, rng, 4) + make(TEST_NEG, 0, rng, 4)


# Final held-out set, written after the lexicon and training templates were
# frozen. Used once for the headline number; never used to tune.
FINAL_POS = [
    "Spearheaded the rollout of {s} and kept it running for two years",
    "Authored {s} modules now used in every service",
    "Refactored legacy code onto {s} and cut incidents",
    "Drove adoption of {s} while building the first production release",
    "Maintained and extended a large {s} codebase",
    "Piloted {s} in staging and then launched it to customers",
    "Responsible for {s} capacity planning and performance",
    "Troubleshot and fixed {s} outages as the primary engineer",
]
FINAL_NEG = [
    "Was introduced to {s} during onboarding sessions",
    "Sent weekly updates to managers about {s} progress",
    "Assisted the recruiting team with {s} job descriptions",
    "Part of a group that evaluated vendors for {s} but made no hands-on contribution",
    "Heard talks on {s} at a conference",
    "Mentioned {s} in the team wiki when summarising meetings",
    "Scheduled and tracked tasks for the {s} migration run by others",
    "Curious about {s} and planning to try it",
]


def final_set(seed=3):
    rng = random.Random(seed)
    return make(FINAL_POS, 1, rng, 4) + make(FINAL_NEG, 0, rng, 4)


# V2 held-out set, written BEFORE the v2 training templates, to measure the improved classifier on
# wording neither training set contains. Includes hard negatives that contain action verbs.
V2_POS = [
    "Took ownership of the {s} stack and was the go-to engineer for incidents",
    "Cut {s} infrastructure spend by a third after redesigning the setup",
    "Wrote the {s} integration that now processes all customer orders",
    "Upgraded the company's {s} deployment with zero downtime",
    "Debugged and resolved a long-standing {s} scaling problem",
    "Built internal {s} tooling used daily by forty engineers",
    "Led a team of four building {s} capabilities for the product",
    "Ran {s} in production for three years, including on-call",
    "Prototyped and then productionised a {s} based workflow",
    "Rewrote the {s} layer for better throughput and testing",
    "Defined {s} standards and implemented them across services",
    "Delivered {s} improvements that raised uptime to 99.95%",
]
V2_NEG = [
    "Self-described {s} expert and passionate about it",
    "Was kept informed about {s} developments by the platform group",
    "Prepared slide decks summarising {s} results for leadership",
    "Took part in a hackathon where others used {s}",
    "Responsible for budgeting of the {s} programme, not its engineering",
    "Nominated as the point of contact for vendor calls about {s}",
    "Reviewed contracts for {s} licences",
    "Studied {s} through a weekend bootcamp",
    "Approved purchase requests relating to {s}",
    "Trained as a {s} practitioner but has not yet worked on a live system",
    "Tracked bugs reported against the {s} component and routed them to owners",
    "Wrote user-facing release notes mentioning {s}",
]


def v2_test_set(seed=4):
    rng = random.Random(seed)
    return make(V2_POS, 1, rng, 3) + make(V2_NEG, 0, rng, 3)


# V2 training templates: more varied structure, plus hard negatives that contain action verbs
# but describe non-engineering activity (documentation, presenting, procurement, organising).
TRAIN2_POS = [
    "Responsible for the {s} service end to end, from design to on-call",
    "Fixed critical {s} bugs and shipped the patches to production",
    "Contributed {s} changes that were merged into the main codebase",
    "Migrated the legacy platform onto {s} over six months",
    "Set up {s} from scratch for the team and documented how it runs",
    "Designed the data model and {s} workflow for the billing system",
    "Created {s} automation that removed hours of manual effort each week",
    "Maintained the {s} cluster and handled capacity and upgrades",
    "Rolled out {s} across all environments and monitored its health",
    "Programmed the core {s} logic behind the recommendation engine",
    "Profiled and tuned the {s} setup, improving throughput by 40%",
    "Engineered {s} based pipelines that run every night in production",
]
TRAIN2_NEG = [
    "Wrote documentation about {s} for the support team",
    "Built a slide deck for an internal {s} training session",
    "Presented a {s} roadmap to clients without implementing it",
    "Managed vendor invoices for the {s} platform",
    "Organised a {s} meetup for the local community",
    "Researched {s} options for a proposal that another team implemented",
    "Gave a short talk about {s} at an internal event",
    "Translated business requirements for a {s} project into tickets",
    "Collected feedback from users of {s} and passed it to the owners",
    "Supervised interns who were learning {s}, without writing the code",
    "Scheduled {s} maintenance windows with the operations calendar",
    "Compared {s} pricing between vendors for the finance team",
]


def train_set_v2(seed=1):
    rng = random.Random(seed)
    return (make(TRAIN_POS, 1, rng) + make(TRAIN_NEG, 0, rng)
            + make(TRAIN2_POS, 1, rng) + make(TRAIN2_NEG, 0, rng))


# V3 held-out set, written before the non-engineering-activity cue was added, so that cue is
# measured on wording it was not shaped by. Used once for the number reported after the cue.
V3_POS = [
    "Pioneered the {s} migration and supported it through two peak seasons",
    "Stabilised a flaky {s} service by rewriting its retry and caching logic",
    "Hands-on owner of {s} releases, writing most of the code personally",
    "Developed a {s} proof of concept and turned it into the live offering",
    "Engineered {s} fixes during a major outage and led the post-incident work",
    "Expanded the {s} footprint from one team to six product groups",
    "Coded and reviewed {s} changes daily as a senior contributor",
    "Streamlined {s} builds, cutting deploy time from forty minutes to ten",
    "Established the {s} baseline architecture and built the first version",
    "Instrumented the {s} platform with metrics and fixed the issues they exposed",
    "Operated and scaled {s} for a product serving two million users",
    "Replaced a brittle script with a robust {s} implementation",
]
V3_NEG = [
    "Drafted the quarterly summary on {s} adoption for the steering committee",
    "Handled correspondence with the {s} supplier about delivery dates",
    "Updated the team calendar with {s} workshop sessions",
    "Compiled a glossary of {s} terms for new joiners",
    "Interviewed candidates for roles involving {s}",
    "Created the agenda and minutes for the {s} working group",
    "Booked venues and caterers for the {s} user conference",
    "Summarised customer complaints about {s} for the product manager",
    "Listed {s} among interests in the personal profile",
    "Watched recorded sessions on {s} during a learning week",
    "Sourced quotations for {s} hardware and licences",
    "Moderated the discussion forum where users asked about {s}",
]


def v3_test_set(seed=5):
    rng = random.Random(seed)
    return make(V3_POS, 1, rng, 3) + make(V3_NEG, 0, rng, 3)


# V4 held-out set, written AFTER the non-work cue lexicon was frozen (V3 and V2 were not clean for it).
# Used once for the headline number of the improved classifier.
V4_POS = [
    "Led the {s} rewrite and personally implemented the hardest modules",
    "Tuned {s} configuration under load and eliminated recurring timeouts",
    "Brought {s} into production for the first time at the company",
    "Wrote automated tests and fixes for the {s} service",
    "Handled {s} upgrades, rollbacks and incident response",
    "Architected the {s} approach used by three product lines",
    "Scaled the {s} workload from a single node to a fleet",
    "Reworked the {s} schema and code paths to remove a bottleneck",
    "Deployed {s} changes weekly and kept the system healthy",
    "Single-handedly built the {s} backend for the mobile app",
    "Hardened the {s} setup against failures and verified it with chaos tests",
    "Implemented {s} support in the in-house framework",
]
V4_NEG = [
    "Was cc'd on emails about {s} but took no action",
    "Kept a reading list of {s} articles",
    "Cheered on the team during the {s} launch party",
    "Applied for an internal training slot in {s}",
    "Passed along {s} questions from customers to the engineers",
    "Had a mentor who worked on {s}",
    "Signed off on timesheets for people working with {s}",
    "Is keen to be assigned to a {s} project one day",
    "Rotated off the {s} project before any development began",
    "Described {s} to prospects during sales calls",
    "Aware that the company uses {s} for some services",
    "Took notes in meetings about {s}",
]


def v4_test_set(seed=6):
    rng = random.Random(seed)
    return make(V4_POS, 1, rng, 3) + make(V4_NEG, 0, rng, 3)
