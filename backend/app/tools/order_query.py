
from collections.abc import Callable, Mapping
from typing import Any

from backend.app.tools.base import BaseTool, ToolDefinition
from backend.app.tools.exceptions import (
    ToolExecutionError,
    ToolPermissionError,
)


class OrderQueryTool(BaseTool):
    """
    Read-only enterprise order query tool.

    User identity and authorization are provided by trusted
    server-side dependencies, never by LLM arguments.

    query_order must return an authorized, field-filtered mapping.
    """

    def __init__(
        self,
        *,
        query_order: Callable[[str], Mapping[str, Any] | None],
        authorize_order: Callable[[str, str], bool],
        get_current_user: Callable[[], str | None],
    ) -> None:
        if not callable(query_order):
            raise ValueError("query_order must be callable.")

        if not callable(authorize_order):
            raise ValueError("authorize_order must be callable.")

        if not callable(get_current_user):
            raise ValueError("get_current_user must be callable.")

        self._query_order = query_order
        self._authorize_order = authorize_order
        self._get_current_user = get_current_user

        self._definition = ToolDefinition(
            name="order_query",
            description=(
                "Read-only enterprise order lookup. "
                "Retrieves an order only when the authenticated "
                "user is authorized to access it."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 100,
                    },
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
            requires_approval=True,
            timeout_seconds=30,
        )

    @property
    def definition(self) -> ToolDefinition:
        return self._definition

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        order_id = arguments["order_id"]

        # 1. Obtain identity exclusively from trusted server context.
        try:
            user_id = self._get_current_user()
        except Exception as exc:
            raise ToolPermissionError(
                "Unable to establish the authenticated user."
            ) from exc

        if not isinstance(user_id, str) or not user_id.strip():
            raise ToolPermissionError(
                "An authenticated user is required."
            )

        # 2. Authorize before querying order details.
        try:
            authorized = self._authorize_order(
                user_id,
                order_id,
            )
        except Exception as exc:
            # Fail closed when authorization cannot be established.
            raise ToolPermissionError(
                "Order access authorization failed."
            ) from exc

        if authorized is not True:
            raise ToolExecutionError(
                "Order not found or access denied."
            )

        # 3. Query only after successful authorization.
        try:
            result = self._query_order(order_id)
        except Exception as exc:
            raise ToolExecutionError(
                "Unable to retrieve the order."
            ) from exc

        if result is None:
            # Keep missing and inaccessible orders indistinguishable.
            raise ToolExecutionError(
                "Order not found or access denied."
            )

        if not isinstance(result, Mapping):
            raise ToolExecutionError(
                "Order repository returned an invalid result."
            )

        # 4. Return a detached result.
        return {
            "order": dict(result),
        }
