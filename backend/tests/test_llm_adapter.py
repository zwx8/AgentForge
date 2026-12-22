from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
from openai import APIStatusError, APITimeoutError

from backend.app.llm import (
    LLMConnectionError,
    LLMResponseError,
    LLMSettings,
    create_llm_client,
)
from backend.app.llm.openai_compatible import OpenAICompatibleLLM


def _json_abort_error() -> APIStatusError:
    request = httpx.Request(
        "POST",
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    )
    response = httpx.Response(400, request=request)
    return APIStatusError(
        "Error code: 400 - Model output became abnormal while generating a "
        "JSON response for response_format. The generation was aborted because "
        "the partial output may be incomplete or invalid JSON.",
        response=response,
        body={
            "error": {
                "message": (
                    "Model output became abnormal while generating a JSON "
                    "response for response_format."
                )
            }
        },
    )


def make_response(content: str):
    """Build a fake OpenAI-compatible response."""

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        model="qwen3:4b-instruct",
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=10,
            total_tokens=30,
        ),
    )


def make_fake_client():
    return Mock()


def test_llm_settings_load_from_environment(monkeypatch):
    monkeypatch.setenv(
        "AGENTFORGE_LLM_PROVIDER",
        "ollama",
    )
    monkeypatch.setenv(
        "AGENTFORGE_LLM_MODEL",
        "qwen3:4b-instruct",
    )
    monkeypatch.setenv(
        "AGENTFORGE_LLM_MAX_RETRIES",
        "2",
    )

    monkeypatch.setenv(
        "AGENTFORGE_LLM_BASE_URL",
        "http://localhost:11434/v1",
    )
    monkeypatch.setenv(
        "AGENTFORGE_LLM_API_KEY",
        "",
    )

    settings = LLMSettings.from_env()

    assert settings.provider == "ollama"
    assert settings.model == "qwen3:4b-instruct"
    assert settings.max_retries == 2


def test_llm_settings_reject_remote_endpoint():
    with pytest.raises(
        ValueError,
        match="local HTTP endpoint",
    ):
        LLMSettings(
            base_url="https://example.com/v1",
        )


def test_factory_creates_ollama_client_with_placeholder_key():
    settings = LLMSettings()

    with patch("backend.app.llm.openai_compatible.OpenAI") as sdk_constructor:
        client = create_llm_client(settings)

    assert isinstance(client, OpenAICompatibleLLM)

    kwargs = sdk_constructor.call_args.kwargs

    assert kwargs["base_url"] == "http://localhost:11434/v1"
    assert kwargs["api_key"] == "ollama"
    assert kwargs["timeout"] == 120.0
    assert kwargs["max_retries"] == 0

    # Verify that system proxy settings are disabled and read timeout is bound.
    http_client = kwargs["http_client"]

    assert http_client._trust_env is False
    assert float(http_client.timeout.read) == 120.0

    http_client.close()


def test_chat_returns_normalized_llm_result():
    fake_client = make_fake_client()

    fake_client.chat.completions.create.return_value = make_response("你好，我是本地 Ollama 模型。")

    llm = OpenAICompatibleLLM(
        LLMSettings(),
        client=fake_client,
    )

    result = llm.chat(
        [
            {
                "role": "user",
                "content": "你好",
            }
        ]
    )

    assert result.content == "你好，我是本地 Ollama 模型。"
    assert result.model == "qwen3:4b-instruct"
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 10
    assert result.total_tokens == 30
    assert result.latency_ms >= 0
    assert result.finish_reason == "stop"

    request_kwargs = fake_client.chat.completions.create.call_args.kwargs

    assert request_kwargs["model"] == "qwen3:4b-instruct"
    assert request_kwargs["temperature"] == 0.2
    assert request_kwargs["max_tokens"] == 2048


def test_chat_json_enables_json_mode():
    fake_client = make_fake_client()

    fake_client.chat.completions.create.return_value = make_response(
        '{"agent_name":"knowledge_agent","enabled":true}'
    )

    llm = OpenAICompatibleLLM(
        LLMSettings(),
        client=fake_client,
    )

    result = llm.chat_json(
        [
            {
                "role": "user",
                "content": "Generate a JSON object.",
            }
        ]
    )

    assert result == {
        "agent_name": "knowledge_agent",
        "enabled": True,
    }

    request_kwargs = fake_client.chat.completions.create.call_args.kwargs

    assert request_kwargs["response_format"] == {
        "type": "json_object",
    }


def test_chat_json_rejects_invalid_json():
    fake_client = make_fake_client()

    fake_client.chat.completions.create.return_value = make_response("This is not JSON.")

    llm = OpenAICompatibleLLM(
        LLMSettings(),
        client=fake_client,
    )

    with pytest.raises(
        LLMResponseError,
        match="invalid JSON",
    ):
        llm.chat_json(
            [
                {
                    "role": "user",
                    "content": "Generate JSON.",
                }
            ]
        )


def test_chat_retries_after_timeout(monkeypatch):
    fake_client = make_fake_client()

    timeout_error = APITimeoutError(
        request=httpx.Request(
            "POST",
            "http://localhost:11434/v1/chat/completions",
        )
    )

    fake_client.chat.completions.create.side_effect = [
        timeout_error,
        make_response("第二次请求成功"),
    ]

    monkeypatch.setattr(
        "backend.app.llm.openai_compatible.time.sleep",
        lambda _: None,
    )

    settings = LLMSettings(
        max_retries=1,
    )

    llm = OpenAICompatibleLLM(
        settings,
        client=fake_client,
    )

    result = llm.chat(
        [
            {
                "role": "user",
                "content": "测试重试",
            }
        ]
    )

    assert result.content == "第二次请求成功"

    assert fake_client.chat.completions.create.call_count == 2


def test_chat_raises_connection_error_after_retries(monkeypatch):
    fake_client = make_fake_client()

    timeout_error = APITimeoutError(
        request=httpx.Request(
            "POST",
            "http://localhost:11434/v1/chat/completions",
        )
    )

    fake_client.chat.completions.create.side_effect = [
        timeout_error,
        timeout_error,
    ]

    monkeypatch.setattr(
        "backend.app.llm.openai_compatible.time.sleep",
        lambda _: None,
    )

    llm = OpenAICompatibleLLM(
        LLMSettings(max_retries=1),
        client=fake_client,
    )

    with pytest.raises(
        LLMConnectionError,
        match="Unable to communicate",
    ):
        llm.chat(
            [
                {
                    "role": "user",
                    "content": "测试连接异常",
                }
            ]
        )

    assert fake_client.chat.completions.create.call_count == 2


def test_list_models_returns_model_names():
    fake_client = make_fake_client()

    fake_client.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="qwen3:4b-instruct"),
            SimpleNamespace(id="llama3.2"),
        ]
    )

    llm = OpenAICompatibleLLM(
        LLMSettings(),
        client=fake_client,
    )

    assert llm.list_models() == [
        "qwen3:4b-instruct",
        "llama3.2",
    ]


def test_truncated_response_preserves_original_content_for_repair():
    fake_client = make_fake_client()
    response = make_response('{"agent_name":"unfinished')
    response.choices[0].finish_reason = "length"
    fake_client.chat.completions.create.return_value = response
    llm = OpenAICompatibleLLM(LLMSettings(), client=fake_client)

    with pytest.raises(LLMResponseError) as caught:
        llm.chat_json([{"role": "user", "content": "create an agent"}])

    assert caught.value.response_content == '{"agent_name":"unfinished'
    assert caught.value.finish_reason == "length"
    assert caught.value.actual_root_type == "truncated"



def test_chat_json_enables_json_schema_mode():
    fake_client = make_fake_client()

    fake_client.chat.completions.create.return_value = (
        make_response('{"passed":true}')
    )

    llm = OpenAICompatibleLLM(
        LLMSettings(
            provider="dashscope",
            model="qwen4-max",
            base_url=(
                "https://dashscope.aliyuncs.com"
                "/compatible-mode/v1"
            ),
            api_key="test-key",
        ),
        client=fake_client,
    )

    schema = {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
        },
        "required": ["passed"],
        "additionalProperties": False,
    }

    result = llm.chat_json(
        [{"role": "user", "content": "Return JSON."}],
        temperature=0.0,
        max_tokens=1024,
        json_schema=schema,
    )

    assert result == {"passed": True}

    kwargs = fake_client.chat.completions.create.call_args.kwargs

    assert kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "structured_response",
            "strict": False,
            "schema": schema,
        },
    }

    assert kwargs["max_completion_tokens"] == 1024
    assert "max_tokens" not in kwargs
    assert kwargs["extra_body"] == {
        "enable_thinking": False,
    }
    assert kwargs["temperature"] == 0.0
    assert fake_client.chat.completions.create.call_count == 1


def test_chat_json_schema_mode_still_rejects_array():
    fake_client = make_fake_client()

    fake_client.chat.completions.create.return_value = (
        make_response('[{"passed":true}]')
    )

    llm = OpenAICompatibleLLM(
        LLMSettings(),
        client=fake_client,
    )

    schema = {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
        },
        "required": ["passed"],
        "additionalProperties": False,
    }

    with pytest.raises(LLMResponseError) as caught:
        llm.chat_json(
            [{"role": "user", "content": "Return JSON."}],
            json_schema=schema,
        )

    assert caught.value.actual_root_type == "list"
    assert caught.value.response_content == '[{"passed":true}]'


def test_chat_retries_transient_json_format_400(monkeypatch):
    fake_client = make_fake_client()
    fake_client.chat.completions.create.side_effect = [
        _json_abort_error(),
        make_response('{"ok":true}'),
    ]
    monkeypatch.setattr(
        "backend.app.llm.openai_compatible.time.sleep",
        lambda _: None,
    )
    llm = OpenAICompatibleLLM(
        LLMSettings(max_retries=1),
        client=fake_client,
    )
    result = llm.chat(
        [{"role": "user", "content": "Return JSON."}],
        json_mode=True,
    )
    assert result.content == '{"ok":true}'
    assert fake_client.chat.completions.create.call_count == 2


def test_chat_json_falls_back_to_json_object_after_schema_abort(monkeypatch):
    fake_client = make_fake_client()
    # First call (schema): abort beyond retries; chat_json then retries without schema.
    fake_client.chat.completions.create.side_effect = [
        _json_abort_error(),
        _json_abort_error(),
        make_response('{"passed":true}'),
    ]
    monkeypatch.setattr(
        "backend.app.llm.openai_compatible.time.sleep",
        lambda _: None,
    )
    schema = {
        "type": "object",
        "properties": {"passed": {"type": "boolean"}},
        "required": ["passed"],
        "additionalProperties": False,
    }
    llm = OpenAICompatibleLLM(
        LLMSettings(max_retries=1),
        client=fake_client,
    )
    result = llm.chat_json(
        [{"role": "user", "content": "Return JSON."}],
        json_schema=schema,
    )
    assert result == {"passed": True}
    assert fake_client.chat.completions.create.call_count == 3
    last_kwargs = fake_client.chat.completions.create.call_args_list[-1].kwargs
    assert last_kwargs["response_format"] == {"type": "json_object"}
