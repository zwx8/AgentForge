"""Optional build-local model routing; no extra classification requests."""

import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from backend.app.llm.base import LLMConnectionError, LLMResponseError
from backend.app.llm.config import LLMSettings
from backend.app.llm.factory import create_llm_client

logger = logging.getLogger(__name__)

_route = ContextVar("model_route", default="primary")


@contextmanager
def file_route(context, *, retry=False):
    kind = context.target_file.kind.value
    tier = "primary"
    if not retry:
        if kind in {"documentation", "config", "dependency"}:
            tier = "light"
        elif kind == "test":
            tier = "balanced"
        elif (
            kind == "source"
            and len(context.target_file.interfaces) <= 2
            and len(context.target_file.depends_on) <= 2
        ):
            tier = "balanced"
    token = _route.set(tier)
    try:
        yield
    finally:
        _route.reset(token)


class ModelRouter:
    def __init__(self, primary, *, balanced=None, light=None):
        self.primary = primary
        self.balanced = balanced
        self.light = light

    def _call(self, method, messages, **kwargs):
        client = {"balanced": self.balanced, "light": self.light}.get(_route.get())
        if client is None or client is self.primary:
            return getattr(self.primary, method)(messages, **kwargs)
        try:
            return getattr(client, method)(messages, **kwargs)
        except LLMResponseError:
            logger.warning("Model route %s response rejected; using primary", _route.get())
        except LLMConnectionError:
            # Only local outages may fall back; cloud errors remain terminal.
            if getattr(getattr(client, "settings", None), "provider", None) != "ollama":
                raise
            logger.warning("Local model route %s unavailable; using primary", _route.get())
        return getattr(self.primary, method)(messages, **kwargs)

    def chat(self, messages, **kwargs):
        return self._call("chat", messages, **kwargs)

    def chat_json(self, messages, **kwargs):
        return self._call("chat_json", messages, **kwargs)

    def close(self):
        seen = set()
        for client in (self.primary, self.balanced, self.light):
            if client is not None and id(client) not in seen:
                seen.add(id(client))
                close = getattr(client, "close", None)
                if callable(close):
                    close()


def _tier_settings(settings, tier, model):
    prefix = f"AGENTFORGE_LLM_{tier.upper()}_"
    provider = os.getenv(prefix + "PROVIDER", "").strip() or settings.provider
    default_url = settings.base_url if provider == settings.provider else {
        "ollama": "http://127.0.0.1:11434/v1",
        "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }.get(provider, "")
    base_url = os.getenv(prefix + "BASE_URL", "").strip() or default_url
    api_key = None if provider == "ollama" else (
        os.getenv(prefix + "API_KEY", "").strip()
        or (settings.api_key if settings.provider == provider else None)
    )
    return replace(settings, provider=provider, model=model, base_url=base_url, api_key=api_key)


def configure_router(primary):
    balanced = os.getenv("AGENTFORGE_LLM_BALANCED_MODEL", "").strip()
    light = os.getenv("AGENTFORGE_LLM_LIGHT_MODEL", "").strip()
    if not balanced and not light:
        return primary
    settings = getattr(primary, "settings", None)
    if not isinstance(settings, LLMSettings):
        settings = LLMSettings.from_env()
    clients = {settings: primary}
    selected = {}
    try:
        for tier, name in (("balanced", balanced), ("light", light)):
            if not name:
                continue
            config = _tier_settings(settings, tier, name)
            if config not in clients:
                clients[config] = create_llm_client(config)
            selected[tier] = clients[config]
    except Exception:
        for client in clients.values():
            if client is not primary:
                client.close()
        raise
    return ModelRouter(primary, **selected)
