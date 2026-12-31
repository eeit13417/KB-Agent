from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", str_strip_whitespace=True)


    database_url: str = "postgresql+psycopg://kbagent:kbagent@localhost:5433/kbagent"
    redis_url: str = "redis://localhost:6379/0"
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"  # docs/specs/gemini-fallback.md
    gemini_input_per_million: float = 0.30
    gemini_output_per_million: float = 2.50
    # Claude, compared in the evaluation only; the app never calls it
    # (docs/specs/claude-comparison.md). An empty key lets the SDK find credentials itself.
    anthropic_api_key: str = ""
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"
    claude_input_per_million: float = 4.0
    claude_output_per_million: float = 20.0
    groq_model: str = "openai/gpt-oss-120b"
    groq_api_key: str = ""
    llm_provider: str = "groq"  # "groq", or "ollama" for local mode (docs/specs/ollama-local.md)
    # Local mode: every model call goes to Ollama on this machine (docs/specs/ollama-local.md)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "kb-qwen3"  # created from ollama/Modelfile
    ollama_timeout_s: float = 120.0  # each Ollama call, and the router's limit in local mode
    ollama_router_thinking: bool = True  # False sends reasoning_effort="none" when routing
    # The agent loop: hand-written, or the same behavior as a LangGraph graph (docs/specs/langgraph-engine.md)
    agent_engine: Literal["loop", "langgraph"] = "loop"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    chunk_size: int = 2000
    chunk_overlap: int = 80
    top_k: int = 10  # chunks given to the model; round r3 measured 5 against 10

    # Chunks found by a hypothetical passage, added after the top_k (docs/specs/current-rule-retrieval.md)
    hyde_model: str = "qwen/qwen3.8-27b"
    hyde_extra: int = 0  # 0 turns the passage search off; round r6 measured it off

    # Follow-up questions rewritten to stand alone before searching (docs/specs/multi-turn.md)
    rewrite_model: str = "qwen/qwen3.8-27b"
    history_turns: int = 3  # previous questions given to the rewrite

    # Limits on /chat (docs/specs/rate-limit.md); 0 rejects every request
    rate_limit_per_minute: int = 5  # per user
    rate_limit_per_day: int = 50  # per user, UTC day
    daily_budget_usd: float = 0.5  # whole site, UTC day
    user_daily_budget_usd: float = 0.1  # per user, UTC day (docs/specs/per-user-budget.md)

    # Retries of the LLM calls a user waits for (docs/specs/llm-retry.md)
    llm_max_retries: int = 2  # retries after the first call; 0 turns retrying off
    llm_retry_base_s: float = 0.5  # wait before the first retry, doubled for each one after
    llm_retry_max_s: float = 2.0  # longest wait, and the longest Retry-After honoured
    llm_timeout_s: float = 20.0  # timeout of each attempt

    # Trace of /chat requests (docs/specs/chat-trace.md)
    trace_file: str = ""  # also append traces to this JSONL file when set (local use)
    trace_questions: bool = False  # keep question text in traces (off in production)

    # Address of the Federal Register search; pointed at an unreachable address to demo a
    # failing tool locally (docs/specs/demo-tools.md)
    federal_register_url: str = "https://www.federalregister.gov/api/v1/documents.json"

    # Signed-in users with these emails see the admin page (docs/specs/agent-actions.md)
    admin_emails: str = ""  # comma-separated

    # Groq Developer tier prices for the answer model, USD per million tokens
    input_per_million: float = 0.15
    output_per_million: float = 0.60
    # Groq's price for cached input tokens, half of input_per_million (docs/specs/prompt-caching.md)
    cached_input_per_million: float = 0.075


settings = Settings()
