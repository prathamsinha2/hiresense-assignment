"""Canonical skill vocabulary and alias handling.

Why a code-side vocabulary: profiles spell the same skill many ways (k8s,
Apache Kafka). Normalising in code is deterministic and free; the LLM is only
needed for what the vocabulary cannot know.
"""
import re
from functools import lru_cache

ALIASES = {
    "Java": ["java", "jdk", "java 8+", "java8", "jvm"],
    "Kafka": ["kafka", "apache kafka", "kafka streams"],
    "Distributed Systems": ["distributed systems", "distributed computing", "dist. systems", "distributed",
                            "horizontally scalable", "replication", "failover", "across regions", "sharding"],
    "Python": ["python"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "Kubernetes": ["kubernetes", "k8s", "kube"],
    "Docker": ["docker", "containers", "containerised", "containerized"],
    "Spark": ["spark", "pyspark"],
    "SQL": ["sql", "relational schemas", "relational database", "slow queries"],
    "Machine Learning": ["machine learning", "ml", "machine-learning"],
    "Feature Store": ["feature store", "feature stores"],
    "Streaming": ["streaming", "real-time", "realtime"],
    "PCI-DSS": ["pci-dss", "pci dss", "pci"],
    "C#": ["c#", ".net", "dotnet"],
    "Node.js": ["node.js", "nodejs", "node"],
    "React": ["react"],
    "AWS": ["aws"],
    "Azure": ["azure"],
    "Airflow": ["airflow"],
    "RabbitMQ": ["rabbitmq"],
    "Pulsar": ["pulsar"],
    "Kotlin": ["kotlin"],
    "Team Leadership": ["team leadership", "led a team", "leadership", "team lead"],
}
# Adjacent, NOT equivalent: used to widen a search, never to mark a must-have met.
ADJACENT = {
    "Kafka": ["RabbitMQ", "Pulsar", "Streaming"],
    "Java": ["Kotlin", "C#"],
    "Go": ["Rust", "Java", "Python"],
    "Kubernetes": ["Docker"],
    "Distributed Systems": ["Kafka", "Streaming"],
}

_LOOKUP = {a: c for c, al in ALIASES.items() for a in al}


def canonical(term):
    return _LOOKUP.get(term.strip().lower())


@lru_cache(maxsize=None)
def find_skills(text):
    """Canonical skills mentioned in free text (whole-word match)."""
    low = text.lower()
    found = []
    for canon, aliases in ALIASES.items():
        for a in aliases:
            if re.search(r"(?<![a-z0-9#+.])" + re.escape(a) + r"(?![a-z0-9#+])", low):
                found.append(canon)
                break
    return tuple(found)
