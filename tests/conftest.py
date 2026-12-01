import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

# Settings a developer may have in a real .env. Tests must behave the same on every machine and must
# never touch a real mailbox, so they start from a clean environment and set what they need themselves.
_PERSONAL_SETTINGS = ("EMAIL_ADDRESS", "EMAIL_APP_PASSWORD", "EMAIL_SMTP_HOST", "EMAIL_SMTP_PORT", "EMAIL_IMAP_HOST",
                      "EMAIL_DRAFT_SERVICE", "ADAM_BRIEFING_TIME", "ADAM_REDIS_URL", "GOOGLE_CALENDAR_ICS_URL", "TAVILY_API_KEY", "BRAVE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "ADAM_GOOGLE_SEARCH", "ADAM_SEARCH_MODEL", "LLM_MODEL", "ADAM_TIMEZONE", "ADAM_REDIS_PREFIX", "ADAM_VECTOR_MEMORY", "ADAM_EMBED_MODEL", "ADAM_MCP_SERVERS")


@pytest.fixture(autouse=True)
def clean_personal_settings(monkeypatch):
    for name in _PERSONAL_SETTINGS:
        monkeypatch.delenv(name, raising=False)
