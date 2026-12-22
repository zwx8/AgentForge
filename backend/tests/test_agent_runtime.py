import pytest

from backend.app.agents.runtime import AgentRuntime
from backend.app.llm.base import LLMMessage
from backend.app.schemas.agent_spec import (
    AgentSpecDefinition,
    ModelConfig,
    RuntimeConfig,
    ToolSpec,
)
from backend.app.tools.approval import ApprovalService
from backend.app.tools.base import BaseTool, ToolDefinition
from backend.app.tools.executor import ToolExecutor
from backend.app.tools.registry import ToolRegistry


class FakeLLMClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages: list[list[LLMMessage]] = []

    def chat_json(
        self,
        messages,
        *,
        temperature=None,
        max_tokens=None,
    ):
        self.calls += 1
        self.messages.append(list(messages))

        if not self.responses:
            raise RuntimeError("No more fake LLM responses.")

        return self.responses.pop(0)


class EchoTool(BaseTool):
    def __init__(self, requires_approval=False):
        self._definition = ToolDefinition(
            name="echo",
            description="Return the supplied text.",
            input_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            requires_approval=requires_approval,
        )
        self.executed_arguments = []

    @property
    def definition(self):
        return self._definition

    def execute(self, arguments):
        self.executed_arguments.append(dict(arguments))
        return {"echo": arguments["text"]}


def make_spec(
    tool=None,
    *,
    require_approval=False,
    max_steps=8,
    max_tool_calls=8,
):
    tools = []

    if tool is not None:
        tools.append(
            ToolSpec(
                name=tool.definition.name,
                description=tool.definition.description,
                input_schema=tool.definition.input_schema,
                status="available",
                requires_approval=tool.definition.requires_approval,
            )
        )

    return AgentSpecDefinition(
        schema_version="1.1",
        name="test_agent",
        goal="Execute a test task using trusted runtime tools.",
        model=ModelConfig(
            provider="ollama",
            model="qwen3:4b-instruct",
            temperature=0.2,
            max_output_tokens=1024,
        ),
        tools=tools,
        runtime=RuntimeConfig(
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            timeout_seconds=30,
            require_approval_for_side_effects=require_approval,
        ),
    )


@pytest.fixture
def runtime_factory():
    executors = []

    def create(
        responses,
        *,
        tool=None,
        approval_service=None,
    ):
        registry = ToolRegistry()

        if tool is not None:
            registry.register(tool)

        executor = ToolExecutor(
            registry,
            approval_service=approval_service,
        )
        executors.append(executor)

        llm = FakeLLMClient(responses)

        runtime = AgentRuntime(
            llm_client=llm,
            registry=registry,
            executor=executor,
            approval_service=approval_service,
        )

        return runtime, llm, registry

    yield create

    for executor in executors:
        executor.close()


def test_runtime_returns_final_answer(runtime_factory):
    runtime, llm, _ = runtime_factory(
        [
            {
                "type": "final",
                "content": "Task completed.",
            }
        ]
    )

    result = runtime.run(
        make_spec(),
        "Complete a simple task.",
    )

    assert result.status == "completed"
    assert result.succeeded is True
    assert result.content == "Task completed."
    assert result.steps == 1
    assert result.tool_calls == 0
    assert llm.calls == 1


def test_runtime_executes_registered_tool(runtime_factory):
    tool = EchoTool()

    runtime, llm, _ = runtime_factory(
        [
            {
                "type": "tool_call",
                "tool_name": "echo",
                "arguments": {"text": "hello"},
            },
            {
                "type": "final",
                "content": "Echo completed.",
            },
        ],
        tool=tool,
    )

    result = runtime.run(
        make_spec(tool),
        "Echo hello.",
    )

    assert result.status == "completed"
    assert result.content == "Echo completed."
    assert result.steps == 2
    assert result.tool_calls == 1

    assert tool.executed_arguments == [
        {"text": "hello"},
    ]

    assert llm.calls == 2


def test_runtime_rejects_tool_not_registered(runtime_factory):
    runtime, llm, _ = runtime_factory(
        [
            {
                "type": "final",
                "content": "Should not execute.",
            }
        ]
    )

    spec = make_spec()

    spec.tools.append(
        ToolSpec(
            name="echo",
            description="Unregistered tool.",
            status="available",
            requires_approval=False,
        )
    )

    result = runtime.run(
        spec,
        "Execute echo.",
    )

    assert result.status == "failed"
    assert llm.calls == 0


def test_runtime_rejects_invalid_tool_arguments(runtime_factory):
    tool = EchoTool()

    runtime, _, _ = runtime_factory(
        [
            {
                "type": "tool_call",
                "tool_name": "echo",
                "arguments": {},
            }
        ],
        tool=tool,
    )

    result = runtime.run(
        make_spec(tool),
        "Execute echo.",
    )

    assert result.status == "failed"
    assert tool.executed_arguments == []


def test_runtime_rejects_planned_tool(runtime_factory):
    runtime, _, _ = runtime_factory(
        [
            {
                "type": "tool_call",
                "tool_name": "echo",
                "arguments": {"text": "hello"},
            }
        ]
    )

    spec = make_spec()

    spec.tools.append(
        ToolSpec(
            name="echo",
            description="Not yet available.",
            status="planned",
            requires_approval=False,
        )
    )

    result = runtime.run(
        spec,
        "Execute echo.",
    )

    assert result.status == "failed"


def test_runtime_pauses_and_resumes_after_approval(runtime_factory):
    tool = EchoTool(requires_approval=True)

    approval_service = ApprovalService(
        authorize_approver=lambda approver_id, tool_name: (
            approver_id == "admin" and tool_name == "echo"
        )
    )

    runtime, llm, _ = runtime_factory(
        [
            {
                "type": "tool_call",
                "tool_name": "echo",
                "arguments": {"text": "approved"},
            },
            {
                "type": "final",
                "content": "Approved execution completed.",
            },
        ],
        tool=tool,
        approval_service=approval_service,
    )

    spec = make_spec(
        tool,
        require_approval=True,
    )

    result = runtime.run(
        spec,
        "Execute the protected echo tool.",
    )

    assert result.status == "approval_required"
    assert result.approval_request_id is not None
    assert tool.executed_arguments == []

    original_goal = spec.goal

    # Mutating the caller's AgentSpec must not change pending state.
    spec.goal = "A different task with a different purpose."

    pending = runtime._pending[result.execution_id]

    assert pending.spec.goal == original_goal

    token = approval_service.approve(
        result.approval_request_id,
        approver_id="admin",
    )

    resumed = runtime.resume(
        result.execution_id,
        token,
    )

    assert resumed.status == "completed"
    assert resumed.content == "Approved execution completed."
    assert resumed.tool_calls == 1

    assert tool.executed_arguments == [
        {"text": "approved"},
    ]

    assert approval_service.get_request(result.approval_request_id).status == "consumed"

    assert llm.calls == 2


def test_runtime_rejects_unknown_pending_execution(runtime_factory):
    approval_service = ApprovalService(authorize_approver=lambda approver_id, tool_name: True)

    runtime, _, _ = runtime_factory(
        [],
        approval_service=approval_service,
    )

    result = runtime.resume(
        "unknown-execution",
        "invalid-token",
    )

    assert result.status == "failed"
    assert result.error == "Pending execution not found or already consumed."


def test_runtime_rejects_invalid_llm_response(runtime_factory):
    runtime, _, _ = runtime_factory(
        [
            {
                "type": "unknown",
            }
        ]
    )

    result = runtime.run(
        make_spec(),
        "Execute a task.",
    )

    assert result.status == "failed"
