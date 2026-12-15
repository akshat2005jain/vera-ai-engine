"""Runtime configuration for the Vera AI Engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _detect_llm_config() -> tuple[str, str, str]:
    """Detect (provider, api_key, ollama_url) from environment variables."""
    explicit_provider = os.environ.get("VERA_LLM_PROVIDER", "").strip().lower()
    explicit_key = os.environ.get("VERA_LLM_API_KEY", "").strip()
    ollama_url = os.environ.get("OLLAMA_URL", "").strip()

    provider_env_map: list[tuple[str, tuple[str, ...]]] = [
        ("gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("anthropic", ("ANTHROPIC_API_KEY",)),
        ("openai", ("OPENAI_API_KEY",)),
        ("deepseek", ("DEEPSEEK_API_KEY",)),
        ("groq", ("GROQ_API_KEY",)),
        ("openrouter", ("OPENROUTER_API_KEY",)),
    ]

    if explicit_provider:
        if explicit_provider in {"none", "off", "disabled", "deterministic"}:
            return ("", "", "")
        if explicit_provider == "ollama":
            return ("ollama", "", ollama_url or "http://localhost:11434")
        if explicit_key:
            return (explicit_provider, explicit_key, ollama_url)
        for prov, env_names in provider_env_map:
            if prov == explicit_provider:
                for env_name in env_names:
                    val = os.environ.get(env_name, "").strip()
                    if val:
                        return (prov, val, ollama_url)
        return (explicit_provider, "", ollama_url)

    for prov, env_names in provider_env_map:
        for env_name in env_names:
            val = os.environ.get(env_name, "").strip()
            if val:
                return (prov, val, ollama_url)

    if explicit_key:
        return ("openai", explicit_key, ollama_url)

    if ollama_url:
        return ("ollama", "", ollama_url)

    return ("", "", "")


@dataclass(slots=True)
class Settings:
    """Application settings loaded from environment variables."""

    # Metadata
    team_name: str = "VeraForge AI"
    team_members: list[str] = field(default_factory=lambda: ["Akshat"])
    contact_email: str = "team@veraforge.ai"
    version: str = "1.0.0"
    submitted_at: str = "2026-04-26T08:00:00Z"
    approach: str = (
        "Zero-overfitting 4-context hybrid composer with atomic version-diff "
        "adaptation, 6-archetype grounding, provenance guardrails, and "
        "state-machine multi-turn replay engine"
    )

    # LLM configuration
    llm_provider: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    ollama_url: str = ""

    # Operational budgets (strictest target across live harness, simulator, and examples)
    tick_deadline_seconds: float = 11.0
    reply_deadline_seconds: float = 11.0
    llm_call_timeout_seconds: float = 7.5
    llm_max_concurrency: int = 6
    max_context_bytes: int = 512_000
    max_actions_per_tick: int = 20

    # Server
    host: str = "0.0.0.0"
    port: int = 8080


def get_settings() -> Settings:
    """Create a Settings object from current environment variables."""
    provider, api_key, ollama_url = _detect_llm_config()

    raw_members = os.environ.get("VERA_TEAM_MEMBERS", "").strip()
    if raw_members:
        members = [m.strip() for m in raw_members.split(",") if m.strip()]
    else:
        members = ["Akshat"]

    default_port = _env_int("PORT", _env_int("VERA_PORT", 8080))

    return Settings(
        team_name=os.environ.get("VERA_TEAM_NAME", "VeraForge AI").strip() or "VeraForge AI",
        team_members=members,
        contact_email=os.environ.get("VERA_CONTACT_EMAIL", "team@veraforge.ai").strip()
        or "team@veraforge.ai",
        version=os.environ.get("VERA_VERSION", "1.0.0").strip() or "1.0.0",
        submitted_at=os.environ.get("VERA_SUBMITTED_AT", "2026-04-26T08:00:00Z").strip()
        or "2026-04-26T08:00:00Z",
        approach=os.environ.get("VERA_APPROACH", "").strip()
        or (
            "Zero-overfitting 4-context hybrid composer with atomic version-diff "
            "adaptation, 6-archetype grounding, provenance guardrails, and "
            "state-machine multi-turn replay engine"
        ),
        llm_provider=provider,
        llm_api_key=api_key,
        llm_model=os.environ.get("VERA_LLM_MODEL", "").strip(),
        ollama_url=ollama_url,
        tick_deadline_seconds=_env_float("VERA_TICK_DEADLINE_S", 11.0),
        reply_deadline_seconds=_env_float("VERA_REPLY_DEADLINE_S", 11.0),
        llm_call_timeout_seconds=_env_float("VERA_LLM_TIMEOUT_S", 7.5),
        llm_max_concurrency=max(1, _env_int("VERA_LLM_CONCURRENCY", 6)),
        max_context_bytes=max(1024, _env_int("VERA_MAX_CONTEXT_BYTES", 512_000)),
        max_actions_per_tick=max(1, min(20, _env_int("VERA_MAX_ACTIONS_PER_TICK", 20))),
        host=os.environ.get("VERA_HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=default_port,
    )
