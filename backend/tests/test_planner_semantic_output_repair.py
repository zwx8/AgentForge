from copy import deepcopy
import pytest
from backend.app.agents.planner.semantic_reviewer import PlanSemanticReviewer
from backend.app.llm.base import LLMResponseError, LLMConnectionError


class Client:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def chat_json(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def valid():
    return {"passed": True, "summary": "covered", "coverage": [{"requirement": "lookup", "covered": True}], "issues": []}


def run(client):
    return PlanSemanticReviewer(client).review(request="lookup customers", plan={"goal": "lookup"})



@pytest.mark.parametrize("raw", ['[{}]', '{bad'])
def test_response_repair(raw):
    error = LLMResponseError("invalid JSON response")
    error.response_content = raw

    client = Client([error, valid()])

    assert run(client).passed
    assert len(client.messages) == 2

    # 第二次调用仍然保留原始系统提示和用户请求。
    assert client.messages[1][:2] == client.messages[0][:2]

    # 不再把第一次的错误响应放入 assistant 历史。
    assert all(
        message["content"] != raw
        for message in client.messages[1]
    )

    # 第二次调用增加了格式修复提示。
    assert client.messages[1][-1]["role"] == "user"
    assert "JSON 对象" in client.messages[1][-1]["content"]




def test_array_root_repair_does_not_replay_tool_array():
    raw = '[{"id":"create_customer","name":"新增客户资料"}]'

    error = LLMResponseError(
        "The model must return a JSON object."
    )
    error.response_content = raw
    error.actual_root_type = "list"
    error.finish_reason = "stop"

    client = Client([error, valid()])

    result = run(client)

    assert result.passed
    assert len(client.messages) == 2

    second_messages = client.messages[1]

    # 原始审核请求仍然存在。
    assert second_messages[0]["role"] == "system"
    assert second_messages[1]["role"] == "user"
    assert "lookup customers" in second_messages[1]["content"]

    # 第一次错误的数组没有被作为 assistant 历史重放。
    assert not any(
        message["role"] == "assistant"
        and message["content"] == raw
        for message in second_messages
    )

    # 明确要求模型不要输出工具定义数组。
    repair_prompt = second_messages[-1]["content"]

    assert "tool_requirements" in repair_prompt
    assert "不要输出工具定义" in repair_prompt
    assert "JSON 对象" in repair_prompt



def test_schema_repair():
    client = Client([{"passed": True}, valid()])
    assert run(client).passed
    assert len(client.messages) == 2


def test_blocking_is_not_repaired():
    result = valid()
    result.update(passed=False, issues=[{"category": "missing_requirement", "severity": "blocking", "requirement": "lookup", "description": "missing lookup"}])
    client = Client([result])
    assert not run(client).passed
    assert len(client.messages) == 1


def test_second_error_terminal():
    client = Client([LLMResponseError("first"), LLMResponseError("second")])
    with pytest.raises(LLMResponseError, match="second"):
        run(client)
    assert len(client.messages) == 2


def test_connection_not_retried():
    client = Client([LLMConnectionError("offline")])
    with pytest.raises(LLMConnectionError):
        run(client)
    assert len(client.messages) == 1


class TokenRecordingClient(Client):
    def __init__(self, responses):
        super().__init__(responses)
        self.kwargs = []

    def chat_json(self, messages, **kwargs):
        self.kwargs.append(dict(kwargs))
        return super().chat_json(messages, **kwargs)


def test_truncated_response_retries_with_larger_token_budget():
    error = LLMResponseError("JSON output truncated")
    error.response_content = '{"passed": true, "summary":'
    error.finish_reason = "length"
    client = TokenRecordingClient([error, valid()])

    assert run(client).passed
    assert [item["max_tokens"] for item in client.kwargs] == [1400, 4096]
    assert len(client.messages) == 2
    # An incomplete JSON fragment is not replayed as an assistant message.
    assert client.messages[1][-1]["role"] == "user"
    assert "被截断" in client.messages[1][-1]["content"]



def test_array_root_error_requests_object_repair():
    error = LLMResponseError("The model must return a JSON object.")
    error.response_content = '[{"passed": true}]'
    error.actual_root_type = "list"
    client = Client([error, valid()])

    result = run(client)

    assert result.passed
    assert len(client.messages) == 2

    repair_prompt = client.messages[1][-1]["content"]

    # 必须明确识别第一次返回的是数组。
    assert "错误地输出了 JSON 数组" in repair_prompt

    # 必须要求重新输出 JSON 对象。
    assert "JSON 对象" in repair_prompt
    assert "根节点必须为 object" in repair_prompt

    # 必须明确区分工具定义和语义审核结果。
    assert "tool_requirements" in repair_prompt
    assert "不要输出工具定义" in repair_prompt

    # 第二次调用必须保留原始审核上下文。
    assert client.messages[1][0] == client.messages[0][0]
    assert client.messages[1][1] == client.messages[0][1]

    # 不得将第一次错误的数组作为 assistant 消息重放。
    assert not any(
        message["role"] == "assistant"
        and message["content"] == error.response_content
        for message in client.messages[1]
    )



def test_second_schema_error_is_terminal():
    client = Client([{"passed": True}, {"passed": True}])
    with pytest.raises(ValueError, match="invalid review result"):
        run(client)
    assert len(client.messages) == 2
