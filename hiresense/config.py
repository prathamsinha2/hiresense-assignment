"""Settings read from environment variables (and an optional local .env file).

Why env vars: the assignment requires an OpenAI-compatible base URL, model and
key that the reviewers can replace with their own. No secret is ever in code.
"""
import os

AS_OF = "2026-12"  # recency is judged against this month


def _load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


class Settings:
    def __init__(self):
        e = os.environ.get
        self.base_url = e("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.model = e("LLM_MODEL", "llama-3.3-70b-versatile")
        self.api_key = e("LLM_API_KEY", "")
        # Tried in order when the main model is rate-limited (429), overloaded (503) or retired (404).
        self.fallback_models = [m.strip() for m in e("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]
        self.db_path = e("HIRESENSE_DB", "hiresense.db")
        self.profiles_path = e("HIRESENSE_PROFILES", "data/profiles.json")
        # Hard limits per session: keep spend and loops bounded.
        self.max_llm_calls = int(e("MAX_LLM_CALLS", "20"))
        self.max_tokens = int(e("MAX_TOKENS", "40000"))
        self.max_steps = int(e("MAX_AGENT_STEPS", "12"))
        # Embedding retrieval is opt-in (SEMANTIC_SEARCH=1): it needs the embedding cache or an API key.
        self.semantic = e("SEMANTIC_SEARCH", "") == "1"
        # Free tier by default; set both to price real runs.
        self.price_in_per_1k = float(e("PRICE_IN_PER_1K", "0"))
        self.price_out_per_1k = float(e("PRICE_OUT_PER_1K", "0"))

    @property
    def llm_enabled(self):
        return bool(self.api_key)
