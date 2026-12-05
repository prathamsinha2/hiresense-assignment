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
