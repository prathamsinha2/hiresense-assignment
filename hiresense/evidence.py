"""Evidence classifier: does a sentence show hands-on use of a skill?

Why a trained model here: the assignment grades judging skills in work
context (depth, not keyword presence). An LLM call per sentence per candidate
is slow and costly at scale; a small linear model over words is cheap, fast,
deterministic and measurable. Baseline: the skill is merely mentioned.

Representation: the skill mention is masked to <S> so the model learns from
the surrounding words (built, operated vs attended, exposure), not from which
skill it is. Features: unigrams and bigrams. Model: logistic regression
trained with SGD and L2, in pure Python (no dependencies).
"""
import json
import math
import os
import random
import re

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "evidence.json")
_W = re.compile(r"[a-z0-9<>#+\-]+")


# Cue lexicons generalise to wording the training set never contained. Verb
# stems are matched by prefix. They are priors; the model still learns weights.
ACTION = ("built", "build", "design", "implement", "develop", "own", "led", "lead", "operat", "tun",
          "wrote", "write", "deliver", "deploy", "maintain", "optimis", "optimiz", "architect",
          "engineer", "ship", "rebuil", "creat", "ran", "run", "migrat", "introduc", "launch",
          "reduc", "improv", "scal", "manag", "orchestrat", "configur", "automat", "rewr", "containeri", "used", "refactor")
EXPOSURE = ("attend", "exposure", "alongside", "familiar", "course", "tutorial", "support", "triage",
            "documentation", "shadow", "observer", "sat in", "limited", "awareness", "learning",
            "coordinat", "reviewed", "runbook", "read about", "administrative", "occasionally",
            "interested", "certification", "related to")


# Activity that mentions a skill but is not engineering work (admin, procurement, events, reporting).
# Verbs like "wrote" or "built" are not enough on their own: a deck or a glossary can be "built".
NONWORK = ("slide", "deck", "invoice", "budget", "vendor", "supplier", "contract", "licen", "purchase",
           "procure", "quotation", "meetup", "conference", "workshop", "webinar", "talk", "present",
           "documentation", "glossary", "release note", "hackathon", "bootcamp", "calendar", "agenda",
           "minutes", "pricing", "feedback", "summar", "newsletter", "wiki", "onboarding", "recruit",
           "interview", "stakeholder", "steering", "correspondence", "forum", "moderat", "venue",
           "catering", "interests", "complaint", "booked", "scheduled", "sourced")


def mask(sentence, skill):
    pat = re.escape(skill)
    return re.sub(pat, " <S> ", sentence, flags=re.I)


def features(sentence, skill):
    toks = _W.findall(mask(sentence, skill).lower())
    f = {}
    for t in toks:
        f["u:" + t] = 1.0
    for a, b in zip(toks, toks[1:]):
        f["b:%s_%s" % (a, b)] = 1.0
    f["len"] = min(len(toks), 30) / 30.0
    low = " ".join(toks)
    if any(re.search(r"\b" + a, low) for a in ACTION):
        f["cue:action"] = 1.0
    if any(re.search(r"\b" + e, low) for e in EXPOSURE):
        f["cue:exposure"] = 1.0
    if any(re.search(r"\b" + n, low) for n in NONWORK):
        f["cue:nonwork"] = 1.0
    return f


class EvidenceModel:
    def __init__(self, w=None, b=0.0):
        self.w = w or {}
        self.b = b
        self._cache = {}  # same sentence+skill recurs across search rounds and ranking
        self.ff = None  # optional feature filter, used only for ablation experiments

    def score(self, sentence, skill):
        key = (sentence, skill)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        val = self._score(sentence, skill)
        self._cache[key] = val
        return val

    def _score(self, sentence, skill):
        f = features(sentence, skill)
        f = self.ff(f) if self.ff else f
        z = self.b + sum(self.w.get(k, 0.0) * v for k, v in f.items())
        return 1.0 / (1.0 + math.exp(-max(min(z, 30), -30)))

    def predict(self, sentence, skill, threshold=0.5):
        return int(self.score(sentence, skill) >= threshold)

    def fit(self, data, epochs=60, lr=0.3, l2=1e-3, seed=0):
        rng = random.Random(seed)
        rows = [((self.ff(features(s, sk)) if self.ff else features(s, sk)), y) for sk, s, y in data]
        for _ in range(epochs):
            rng.shuffle(rows)
            for f, y in rows:
                z = self.b + sum(self.w.get(k, 0.0) * v for k, v in f.items())
                p = 1.0 / (1.0 + math.exp(-max(min(z, 30), -30)))
                g = p - y
                for k, v in f.items():
                    self.w[k] = self.w.get(k, 0.0) - lr * (g * v + l2 * self.w.get(k, 0.0))
                self.b -= lr * g
        return self

    def save(self, path=MODEL_PATH):
        with open(path, "w") as fh:
            json.dump({"b": self.b, "w": {k: round(v, 4) for k, v in self.w.items() if abs(v) > 1e-3}}, fh)

    @classmethod
    def load(cls, path=MODEL_PATH):
        with open(path) as fh:
            d = json.load(fh)
        return cls(d["w"], d["b"])


def metrics(pairs):
    """pairs: list of (true, pred). Returns precision, recall, f1, accuracy for class 1."""
    tp = sum(1 for t, p in pairs if t == 1 and p == 1)
    fp = sum(1 for t, p in pairs if t == 0 and p == 1)
    fn = sum(1 for t, p in pairs if t == 1 and p == 0)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = sum(1 for t, p in pairs if t == p) / len(pairs)
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "accuracy": round(acc, 3), "n": len(pairs)}
