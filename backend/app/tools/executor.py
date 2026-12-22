from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)
from concurrent.futures import (
    TimeoutError as FutureTimeoutError,
)
from threading import Lock
from time import perf_counter
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JSONSchemaValidationError

from backend.app.tools.approval import (
    ApprovalConsumer,
    ApprovalError,
)
from backend.app.tools.exceptions import (
    ToolExecutionError,
    ToolLimitExceededError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from backend.app.tools.registry import ToolRegistry
from backend.app.tools.result import ToolResult


class ToolExecutor:
    """Execute trusted registered tools with validation and limits."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        max_tool_calls: int = 8,
        max_workers: int = 4,
        approval_service: ApprovalConsumer | None = None,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive.")

        if max_workers < 1:
            raise ValueError("max_workers must be positive.")

        self._registry = registry
        self._approval_service = approval_service
        self._max_tool_calls = max_tool_calls

        self._pool = ThreadPoolExecutor(max_workers=max_workers)

        self._calls = 0
        self._lock = Lock()
        self._closed = False

    def _reserve_call(self) -> None:
        """Atomically reserve one tool execution slot."""

        with self._lock:
            if self._closed:
                raise ToolExecutionError("Executor is closed.")

            if self._calls >= self._max_tool_calls:
                raise ToolLimitExceededError("Maximum tool call limit exceeded.")

            self._calls += 1

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        approval_token: str | None = None,
    ) -> ToolResult:
        """Validate, authorize and execute a registered tool."""

        started = perf_counter()

        try:
            # 1. Retrieve trusted registered tool.
            tool = self._registry.get(tool_name)
            definition = self._registry.get_definition(tool_name)

            # 2. Validate argument type.
            if not isinstance(arguments, dict):
                raise ToolValidationError("Tool arguments must be a JSON object.")

            # 3. Validate arguments against JSON Schema.
            try:
                Draft202012Validator(definition.input_schema).validate(arguments)

            except JSONSchemaValidationError as exc:
                raise ToolValidationError(f"Invalid tool arguments: {exc.message}") from exc

            # 4. Require and consume approval token when needed.
            if definition.requires_approval:
                if self._approval_service is None:
                    raise ToolPermissionError(f"Tool '{tool_name}' requires an approval service.")

                if approval_token is None:
                    raise ToolPermissionError(f"Tool '{tool_name}' requires an approval token.")

                try:
                    self._approval_service.consume(
                        approval_token,
                        tool_name=tool_name,
                        arguments=arguments,
                    )

                except ApprovalError as exc:
                    raise ToolPermissionError("Tool approval verification failed.") from exc

            # 5. Reserve execution capacity.
            self._reserve_call()

            # 6. Execute tool in worker thread.
            future: Future[Any] = self._pool.submit(
                tool.execute,
                arguments,
            )

            try:
                output = future.result(timeout=definition.timeout_seconds)

            except FutureTimeoutError as exc:
                # Cancels only if execution has not started.
                # Python cannot forcibly terminate a running thread.
                future.cancel()

                raise ToolTimeoutError(f"Tool '{tool_name}' timed out.") from exc

            # 7. Return normalized result.
            return ToolResult(
                tool_name=tool_name,
                status="success",
                output=output,
                execution_time_ms=(perf_counter() - started) * 1000,
            )

        except (
            ToolPermissionError,
            ToolValidationError,
            ToolNotFoundError,
            ToolLimitExceededError,
            ToolTimeoutError,
            ToolExecutionError,
        ):
            raise

        except Exception as exc:
            raise ToolExecutionError(f"Tool '{tool_name}' execution failed.") from exc

    def close(self, *, wait: bool = True) -> None:
        """Shut down the executor safely."""

        with self._lock:
            if self._closed:
                return

            self._closed = True

        self._pool.shutdown(
            wait=wait,
            cancel_futures=True,
        )

    def __enter__(self) -> "ToolExecutor":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
