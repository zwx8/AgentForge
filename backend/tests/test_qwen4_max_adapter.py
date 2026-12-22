from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.app.llm.base import LLMResponseError
from backend.app.llm.config import LLMSettings
from backend.app.llm.openai_compatible import OpenAICompatibleLLM


@pytest.mark.parametrize("json_mode", [False, True])
def test_qwen4_request_and_truncation(json_mode):
    sdk = Mock()
    sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'), finish_reason="stop")]
    )
    llm = OpenAICompatibleLLM(LLMSettings(provider="dashscope", model="qwen4-max", api_key="fake", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"), client=sdk)
    messages = [{"role": "user", "content": "Return JSON"}]
    llm.chat(messages, max_tokens=256, json_mode=json_mode)
    kwargs = sdk.chat.completions.create.call_args.kwargs
    assert kwargs["max_completion_tokens"] == 256
    assert "max_tokens" not in kwargs
    assert kwargs["extra_body"] == {"enable_thinking": False}
    assert ("response_format" in kwargs) == json_mode
    sdk.chat.completions.create.return_value.choices[0].finish_reason = "length"
    with pytest.raises(LLMResponseError, match="output truncated"):
        llm.chat(messages, max_tokens=256, json_mode=json_mode)
