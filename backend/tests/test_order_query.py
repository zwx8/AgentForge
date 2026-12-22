
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JSONSchemaValidationError

from backend.app.tools.exceptions import (
    ToolExecutionError,
    ToolPermissionError,
)
from backend.app.tools.order_query import OrderQueryTool


@pytest.fixture
def query_order():
    return Mock(
        return_value={
            "order_id": "ORD-001",
            "status": "shipped",
            "total_amount": 199.0,
        }
    )


@pytest.fixture
def authorize_order():
    return Mock(return_value=True)


@pytest.fixture
def get_current_user():
    return Mock(return_value="user-001")


@pytest.fixture
def tool(query_order, authorize_order, get_current_user):
    return OrderQueryTool(
        query_order=query_order,
        authorize_order=authorize_order,
        get_current_user=get_current_user,
    )


def test_definition(tool):
    definition = tool.definition

    assert definition.name == "order_query"
    assert definition.requires_approval is True
    assert definition.timeout_seconds == 30
    assert definition.input_schema["required"] == ["order_id"]


def test_execute_returns_order(
    tool,
    query_order,
    authorize_order,
    get_current_user,
):
    result = tool.execute(
        {"order_id": "ORD-001"}
    )

    assert result["order"]["order_id"] == "ORD-001"
    assert result["order"]["status"] == "shipped"

    get_current_user.assert_called_once_with()

    authorize_order.assert_called_once_with(
        "user-001",
        "ORD-001",
    )

    query_order.assert_called_once_with("ORD-001")


def test_execute_rejects_missing_user(
    tool,
    get_current_user,
    authorize_order,
    query_order,
):
    get_current_user.return_value = None

    with pytest.raises(ToolPermissionError):
        tool.execute({"order_id": "ORD-001"})

    authorize_order.assert_not_called()
    query_order.assert_not_called()


def test_execute_rejects_authorization_failure(
    tool,
    authorize_order,
    query_order,
):
    authorize_order.return_value = False

    with pytest.raises(ToolExecutionError):
        tool.execute({"order_id": "ORD-001"})

    query_order.assert_not_called()


def test_execute_fails_closed_when_authorization_errors(
    tool,
    authorize_order,
    query_order,
):
    authorize_order.side_effect = RuntimeError("Database error")

    with pytest.raises(ToolPermissionError):
        tool.execute({"order_id": "ORD-001"})

    query_order.assert_not_called()


def test_execute_handles_missing_order(
    tool,
    query_order,
):
    query_order.return_value = None

    with pytest.raises(
        ToolExecutionError,
        match="Order not found or access denied",
    ):
        tool.execute({"order_id": "ORD-001"})


def test_execute_handles_query_failure(
    tool,
    query_order,
):
    query_order.side_effect = RuntimeError("Database error")

    with pytest.raises(
        ToolExecutionError,
        match="Unable to retrieve the order",
    ):
        tool.execute({"order_id": "ORD-001"})


def test_execute_rejects_invalid_repository_result(
    tool,
    query_order,
):
    query_order.return_value = "invalid-result"

    with pytest.raises(ToolExecutionError):
        tool.execute({"order_id": "ORD-001"})


def test_execute_schema_rejects_client_user_id(tool):
    validator = Draft202012Validator(
        tool.definition.input_schema
    )

    with pytest.raises(JSONSchemaValidationError):
        validator.validate(
            {
                "order_id": "ORD-001",
                "user_id": "attacker-user",
            }
        )
