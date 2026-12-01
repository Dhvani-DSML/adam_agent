"""Runtime settings, read from environment variables (or a .env file).

Every LLM provider below speaks the OpenAI "chat completions + tools" API, so
one client works for all of them. Switching provider is a one-line change in
.env, which keeps the agent code itself provider-agnostic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional; plain environment variables also work.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# provider -> (base_url, env var holding the key, default model)
PROVIDERS: dict[str, tuple[str, str | None, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-4o-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-3.8-flash"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "ollama": ("http://localhost:11434/v1", None, "qwen2.5:7b"),
}


def _csv(value: str) -> set[str]:
    return {v.strip() for v in value.split(",") if v.strip()}



def _fallbacks(text: str) -> list:
    """Parse LLM_FALLBACK_MODELS: comma-separated; `model` stays on the current provider, `provider:model`
    (e.g. `groq:openai/gpt-oss-120b`, `ollama:qwen2.5:7b`) switches provider. Providers whose API key is
    missing are skipped, so a half-configured list can never break startup."""
    out: list = []
    for item in (t.strip() for t in text.split(",")):
        if not item:
            continue
        name, _, model = item.partition(":")
        if model and name.lower() in PROVIDERS:
            base_url, key_env, _default = PROVIDERS[name.lower()]
            key = os.getenv(key_env) if key_env else "ollama"
            if key:
                out.append((model, base_url, key))
        else:
            out.append(item)
    return out


@dataclass
class Settings:
    provider: str = "gemini"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.2
    fallback_models: list = field(default_factory=list)  # model names, or (model, base_url, api_key) for another provider

    max_steps: int = 20            # hard cap on think->act iterations per goal
    max_reflections: int = 2       # how many times the critic may send work back
    tool_output_chars: int = 4000  # observations longer than this are truncated

    workspace: Path = Path("workspace")   # the only folder ADAM may touch
    data_dir: Path = Path("data")         # memory, reminders
    runs_dir: Path = Path("runs")         # JSONL trace of every run
    auto_approve: set[str] = field(default_factory=set)  # risky tools allowed without asking

    voice: bool = False
    watch_interval: int = 20       # seconds between environment checks in watch mode
    watch_dir: str = "inbox"       # sub-folder of the workspace watched for new files
    startup_briefing: bool = True  # brief the user the first time ADAM is started each day
    briefing_time: str = "08:00"   # daily email briefing in watch mode (HH:MM, empty = off)
    review: str = "always"         # self-review: always | never | auto (only runs that changed something)
    stream: bool = False           # show and speak the answer while it is being written

    @classmethod
    def from_env(cls) -> Settings:
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        if provider not in PROVIDERS and not os.getenv("LLM_BASE_URL"):
            raise SystemExit(f"Unknown LLM_PROVIDER '{provider}'. Use one of {sorted(PROVIDERS)} or set LLM_BASE_URL.")
        base_url, key_env, model = PROVIDERS.get(provider, ("", None, ""))
        api_key = os.getenv("LLM_API_KEY") or (os.getenv(key_env) if key_env else None) or ("ollama" if provider == "ollama" else "")
        return cls(
            provider=provider,
            model=os.getenv("LLM_MODEL", model),
            base_url=os.getenv("LLM_BASE_URL", base_url),
            api_key=api_key,
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
            fallback_models=_fallbacks(os.getenv("LLM_FALLBACK_MODELS", "")),
            max_steps=int(os.getenv("ADAM_MAX_STEPS", "20")),
            max_reflections=int(os.getenv("ADAM_MAX_REFLECTIONS", "2")),
            workspace=Path(os.getenv("ADAM_WORKSPACE", "workspace")),
            data_dir=Path(os.getenv("ADAM_DATA_DIR", "data")),
            runs_dir=Path(os.getenv("ADAM_RUNS_DIR", "runs")),
            auto_approve=_csv(os.getenv("ADAM_AUTO_APPROVE", "")),
            voice=os.getenv("ADAM_VOICE", "0") == "1",
            watch_interval=int(os.getenv("ADAM_WATCH_INTERVAL", "20")),
            watch_dir=os.getenv("ADAM_WATCH_DIR", "inbox"),
            startup_briefing=os.getenv("ADAM_STARTUP_BRIEFING", "on").strip().lower() not in ("off", "0", "false", "no"),
            briefing_time=os.getenv("ADAM_BRIEFING_TIME", "08:00").strip(),
            review=os.getenv("ADAM_REVIEW", "auto").strip().lower(),
            stream=os.getenv("ADAM_STREAM", "1") != "0",
        )

    def ensure_dirs(self) -> None:
        for d in (self.workspace, self.data_dir, self.runs_dir, self.workspace / self.watch_dir):
            d.mkdir(parents=True, exist_ok=True)
