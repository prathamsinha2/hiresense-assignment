"""OpenAI-compatible chat client with cache, budget and JSON repair.

Why stdlib urllib: no dependency to install, works against any
OpenAI-compatible server (Groq, Gemini, Ollama, OpenRouter). Why a cache: it
makes evaluation reproducible and avoids paying twice for identical calls.
Why hard budgets: the assignment requires limits on steps and spend.
"""
import hashlib
import json
import re
import time
import urllib.error
import urllib.request

from . import log

L = log.get(__name__)


class BudgetExceeded(Exception):
    pass


class LLMError(Exception):
    pass


class LLM:
    def __init__(self, settings, cache=None, tracer=None):
        self.s = settings
        self.cache = cache
        self.tracer = tracer
        self.calls = 0
        self.tokens = 0
        self.cost = 0.0

    def _key(self, messages):
        raw = json.dumps([self.s.model, messages], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def chat(self, messages, purpose="chat", temperature=0.0):
        if not self.s.llm_enabled:
            raise LLMError("no LLM_API_KEY configured")
        key = self._key(messages)
        if self.cache is not None:
            hit = self.cache.cache_get(key)
            if hit is not None:
                L.info("LLM %s: cache hit, no call made", purpose)
                self._trace(purpose, messages, hit, 0, 0, 0.0, 0.0, cached=True)
                return hit
        if self.calls >= self.s.max_llm_calls or self.tokens >= self.s.max_tokens:
            L.warning("LLM budget exhausted (%d calls, %d tokens): refusing %s", self.calls, self.tokens, purpose)
            raise BudgetExceeded("LLM budget exhausted (%d calls, %d tokens)" % (self.calls, self.tokens))
        t0 = time.time()
        data, used, failures = None, None, []
        for model in [self.s.model] + list(self.s.fallback_models):
            try:
                data = self._post(model, messages, temperature)
                used = model
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 503, 404):  # quota, overload, retired: try the next model
                    failures.append("%s: HTTP %d" % (model, e.code))
                    L.warning("LLM model %s returned HTTP %d: trying the next model", model, e.code)
                    continue
                L.warning("LLM %s failed: HTTP %d from %s", purpose, e.code, model)
                raise LLMError("LLM request failed: HTTP %d" % e.code)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                L.warning("LLM %s failed: %s", purpose, e)
                raise LLMError("LLM request failed: %s" % e)
        if data is None:
            raise LLMError("all models unavailable (%s)" % "; ".join(failures))
        if failures and self.tracer:
            self.tracer("llm_failover", {"failed": failures}, {"used": used}, decision="switched model")
        dt = time.time() - t0
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LLMError("malformed LLM response")
        u = data.get("usage") or {}
        tin, tout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        cost = tin / 1000 * self.s.price_in_per_1k + tout / 1000 * self.s.price_out_per_1k
        self.calls += 1
        self.tokens += tin + tout
        self.cost += cost
        if self.cache is not None:
            self.cache.cache_set(key, text)
        L.info("LLM %s: model %s, %d in / %d out tokens, %.0f ms, call %d of %d",
               purpose, used, tin, tout, dt * 1000, self.calls, self.s.max_llm_calls)
        L.debug("LLM %s reply: %s", purpose, log.clip(text))
        self._trace(purpose, messages, text, tin, tout, cost, dt, cached=False)
        return text

    def _post(self, model, messages, temperature):
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature}).encode()
        req = urllib.request.Request(
            self.s.base_url.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.s.api_key})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)

    def json_chat(self, messages, validate, purpose="json", retries=1):
        """Ask for JSON; on malformed or invalid output retry once with the error."""
        msgs = list(messages)
        last = None
        for _ in range(retries + 1):
            text = self.chat(msgs, purpose=purpose)
            try:
                obj = parse_json(text)
                validate(obj)
                return obj
            except (ValueError, KeyError, TypeError) as e:
                last = e
                L.warning("LLM %s returned invalid JSON (%s): asking once more", purpose, e)
                msgs = msgs + [{"role": "assistant", "content": text},
                               {"role": "user", "content": "That was invalid (%s). Reply with only valid JSON." % e}]
        raise LLMError("could not get valid JSON: %s" % last)

    def _trace(self, purpose, messages, out, tin, tout, cost, dt, cached):
        if self.tracer:
            self.tracer("llm_call", {"purpose": purpose, "cached": cached},
                        {"chars_out": len(out)}, tokens=tin + tout, cost=cost, seconds=dt)


def parse_json(text):
    """Tolerate code fences and surrounding prose."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object found")
    return json.loads(m.group(0))
