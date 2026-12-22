from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.app.llm.base import LLMConnectionError, LLMResponseError
from backend.app.llm.routing import ModelRouter, configure_router, file_route
from backend.app.llm.telemetry import BuildMetrics


def context(kind):
    return SimpleNamespace(
        target_file=SimpleNamespace(kind=SimpleNamespace(value=kind), interfaces=[], depends_on=[])
    )


@pytest.mark.parametrize(
    "kind,tier",
    [
        ("source", "balanced"),
        ("test", "balanced"),
        ("documentation", "light"),
        ("config", "light"),
        ("resource", "primary"),
    ],
)
def test_route(kind, tier):
    clients = {name: Mock() for name in ("primary", "balanced", "light")}
    router = ModelRouter(**clients)
    with file_route(context(kind)):
        router.chat_json([])
    clients[tier].chat_json.assert_called_once()
    router.chat_json([])
    assert clients["primary"].chat_json.call_count == 1 + int(tier == "primary")


def test_retry_primary():
    primary, light = Mock(), Mock()
    with file_route(context("documentation"), retry=True):
        ModelRouter(primary, light=light).chat_json([])
    primary.chat_json.assert_called_once()
    light.chat_json.assert_not_called()


def test_response_fallback():
    primary, light = Mock(), Mock()
    light.chat_json.side_effect = LLMResponseError("bad JSON")
    with file_route(context("documentation")):
        ModelRouter(primary, light=light).chat_json([])
    primary.chat_json.assert_called_once()
    light.chat_json.assert_called_once()


def test_no_connection_fallback():
    primary, light = Mock(), Mock()
    light.chat_json.side_effect = LLMConnectionError("offline")
    with file_route(context("documentation")), pytest.raises(LLMConnectionError):
        ModelRouter(primary, light=light).chat_json([])
    primary.chat_json.assert_not_called()


def test_disabled(monkeypatch):
    for name in ("BALANCED", "LIGHT"):
        monkeypatch.delenv(f"AGENTFORGE_LLM_{name}_MODEL", raising=False)
    primary = Mock()
    assert configure_router(primary) is primary


def test_model_metrics():
    metrics = BuildMetrics()
    for name in ("a", "b", "a"):
        metrics.begin_call(False, name)
        metrics.end_call(None, False, 0.1, name)
    snapshot = metrics.snapshot()
    assert snapshot["models"]["a"]["calls"] == 2
    assert snapshot["models"]["b"]["unknown_usage"] == 1
    assert snapshot["model"]["calls"] == 3


@pytest.fixture
def hybrid(monkeypatch):
    from backend.app.llm.config import LLMSettings
    from backend.app.llm import routing

    primary = Mock()
    primary.settings = LLMSettings(provider="dashscope", model="qwen4-max",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1", api_key="test-key")
    for tier in ("BALANCED", "LIGHT"):
        for field in ("MODEL", "PROVIDER", "BASE_URL", "API_KEY"):
            monkeypatch.delenv(f"AGENTFORGE_LLM_{tier}_{field}", raising=False)
    monkeypatch.setenv("AGENTFORGE_LLM_BALANCED_MODEL", "qwen4-35b-a3b")
    monkeypatch.setenv("AGENTFORGE_LLM_LIGHT_MODEL", "qwen3:4b-instruct")
    monkeypatch.setenv("AGENTFORGE_LLM_LIGHT_PROVIDER", "ollama")
    def create(settings):
        client = Mock()
        client.settings = settings
        return client
    monkeypatch.setattr(routing, "create_llm_client", create)
    return configure_router(primary)


def test_hybrid_settings(hybrid):
    assert hybrid.balanced.settings.provider == "dashscope"
    assert hybrid.balanced.settings.api_key == "test-key"
    assert hybrid.light.settings.provider == "ollama"
    assert hybrid.light.settings.base_url == "http://127.0.0.1:11434/v1"
    assert hybrid.light.settings.api_key is None


@pytest.mark.parametrize("method", ["chat", "chat_json"])
def test_hybrid_dispatch(hybrid, method):
    for kind, tier in (("documentation", "light"), ("test", "balanced"), ("resource", "primary")):
        with file_route(context(kind)):
            getattr(hybrid, method)([], max_tokens=42)
        getattr(getattr(hybrid, tier), method).assert_called_once_with([], max_tokens=42)


def test_local_connection_fallback(hybrid):
    hybrid.light.chat_json.side_effect = LLMConnectionError("offline")
    with file_route(context("config")):
        hybrid.chat_json([])
    hybrid.primary.chat_json.assert_called_once()
    hybrid.balanced.chat_json.assert_not_called()


def test_cloud_connection_terminal(hybrid):
    hybrid.balanced.chat_json.side_effect = LLMConnectionError("offline")
    with file_route(context("test")), pytest.raises(LLMConnectionError):
        hybrid.chat_json([])
    hybrid.primary.chat_json.assert_not_called()


def test_hybrid_close(hybrid):
    hybrid.close()
    for client in (hybrid.primary, hybrid.balanced, hybrid.light):
        client.close.assert_called_once()


def test_json_schema_is_forwarded_to_primary():
    primary = Mock()
    balanced = Mock()
    light = Mock()

    router = ModelRouter(
        primary,
        balanced=balanced,
        light=light,
    )

    messages = [
        {"role": "user", "content": "Return JSON."}
    ]

    schema = {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
        },
        "required": ["passed"],
    }

    primary.chat_json.return_value = {
        "passed": True,
    }

    result = router.chat_json(
        messages,
        temperature=0.0,
        max_tokens=1024,
        json_schema=schema,
    )

    assert result == {"passed": True}

    primary.chat_json.assert_called_once_with(
        messages,
        temperature=0.0,
        max_tokens=1024,
        json_schema=schema,
    )

    balanced.chat_json.assert_not_called()
    light.chat_json.assert_not_called()