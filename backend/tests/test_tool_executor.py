import threading

import pytest

from backend.app.tools.approval import ApprovalService
from backend.app.tools.base import BaseTool, ToolDefinition
from backend.app.tools.exceptions import (
    ToolExecutionError,
    ToolLimitExceededError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from backend.app.tools.executor import ToolExecutor
from backend.app.tools.registry import ToolRegistry


class EchoTool(BaseTool):
    """A simple tool used for executor tests."""

    def __init__(
        self,
        *,
        requires_approval: bool = False,
        timeout_seconds: int = 5,
    ) -> None:
        self._definition = ToolDefinition(
            name="echo_tool",
            description="Return the supplied value.",
            input_schema={
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                },
                "required": ["value"],
                "additionalProperties": False,
            },
            requires_approval=requires_approval,
            timeout_seconds=timeout_seconds,
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    def execute(self, arguments: dict) -> dict:
        return {"echo": arguments["value"]}


class FailingTool(EchoTool):
    """A tool that deliberately raises an exception."""

    def execute(self, arguments: dict) -> dict:
        raise RuntimeError("Internal test failure")


class BlockingTool(EchoTool):
    """A tool that waits until explicitly released."""

    def __init__(self, release_event: threading.Event) -> None:
        super().__init__(timeout_seconds=1)
        self.release_event = release_event

    def execute(self, arguments: dict) -> dict:
        self.release_event.wait(timeout=3)
        return {"finished": True}


@pytest.fixture
def registry() -> ToolRegistry:
    result = ToolRegistry()
    result.register(EchoTool())
    return result


@pytest.fixture
def executor(registry: ToolRegistry):
    instance = ToolExecutor(registry)
    yield instance
    instance.close()


def test_executor_runs_registered_tool(executor: ToolExecutor):
    result = executor.execute(
        "echo_tool",
        {"value": "AgentForge"},
    )

    assert result.status == "success"
    assert result.succeeded is True
    assert result.tool_name == "echo_tool"
    assert result.output == {"echo": "AgentForge"}
    assert result.execution_time_ms >= 0


def test_executor_rejects_unknown_tool(executor: ToolExecutor):
    with pytest.raises(ToolNotFoundError):
        executor.execute(
            "unknown_tool",
            {"value": "test"},
        )


def test_executor_rejects_missing_required_argument(
    executor: ToolExecutor,
):
    with pytest.raises(ToolValidationError):
        executor.execute(
            "echo_tool",
            {},
        )


def test_executor_rejects_additional_argument(
    executor: ToolExecutor,
):
    with pytest.raises(ToolValidationError):
        executor.execute(
            "echo_tool",
            {
                "value": "test",
                "unexpected": "not allowed",
            },
        )


def test_executor_rejects_non_dict_arguments(
    executor: ToolExecutor,
):
    with pytest.raises(ToolValidationError):
        executor.execute(
            "echo_tool",
            ["invalid"],
        )


def test_executor_requires_human_approval():
    registry = ToolRegistry()
    registry.register(EchoTool(requires_approval=True))

    with ToolExecutor(registry) as instance:
        with pytest.raises(ToolPermissionError):
            instance.execute(
                "echo_tool",
                {"value": "test"},
            )


def test_executor_accepts_approved_tool():
    registry = ToolRegistry()
    registry.register(EchoTool(requires_approval=True))

    # 1. 初始化审批服务
    approval_service = ApprovalService(
        authorize_approver=lambda user, tool: user == "admin",
        default_ttl_seconds=300,
    )

    # 2. 准备工具参数
    arguments = {"value": "approved"}

    # 3. 创建审批请求
    request = approval_service.create_request(
        tool_name="echo_tool",
        arguments=arguments,
        requester_id="agent-001",
    )

    assert request.status == "pending"

    # 4. 管理员批准请求，获得一次性 Token
    token = approval_service.approve(
        request.id,
        approver_id="admin",
    )

    assert isinstance(token, str)

    assert approval_service.get_request(request.id).status == "approved"

    # 5. 将审批服务注入 Executor
    with ToolExecutor(
        registry,
        approval_service=approval_service,
    ) as instance:
        result = instance.execute(
            "echo_tool",
            arguments,
            approval_token=token,
        )

    # 6. 验证执行结果
    assert result.status == "success"
    assert result.output == {"echo": "approved"}

    # 7. 验证 Token 已经被消费
    assert approval_service.get_request(request.id).status == "consumed"


def test_executor_wraps_tool_internal_exception():
    registry = ToolRegistry()
    registry.register(FailingTool())

    with ToolExecutor(registry) as instance:
        with pytest.raises(ToolExecutionError):
            instance.execute(
                "echo_tool",
                {"value": "test"},
            )


def test_executor_enforces_call_limit():
    registry = ToolRegistry()
    registry.register(EchoTool())

    with ToolExecutor(
        registry,
        max_tool_calls=1,
    ) as instance:
        first = instance.execute(
            "echo_tool",
            {"value": "first"},
        )

        assert first.succeeded is True

        with pytest.raises(ToolLimitExceededError):
            instance.execute(
                "echo_tool",
                {"value": "second"},
            )


def test_executor_rejects_execution_after_close():
    registry = ToolRegistry()
    registry.register(EchoTool())

    instance = ToolExecutor(registry)
    instance.close()

    with pytest.raises(ToolExecutionError):
        instance.execute(
            "echo_tool",
            {"value": "test"},
        )


def test_executor_rejects_invalid_configuration():
    registry = ToolRegistry()

    with pytest.raises(ValueError):
        ToolExecutor(registry, max_tool_calls=0)

    with pytest.raises(ValueError):
        ToolExecutor(registry, max_workers=0)


def test_executor_times_out_blocking_tool():
    registry = ToolRegistry()
    release_event = threading.Event()
    registry.register(BlockingTool(release_event))

    instance = ToolExecutor(registry)

    try:
        with pytest.raises(ToolTimeoutError):
            instance.execute(
                "echo_tool",
                {"value": "timeout"},
            )
    finally:
        # Release the worker because Python cannot forcibly
        # terminate an already-running thread.
        release_event.set()
        instance.close(wait=True)
