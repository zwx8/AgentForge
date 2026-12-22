from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.app.tools.approval import (
    ApprovalPermissionError,
    ApprovalService,
    ApprovalStateError,
    ApprovalTokenError,
)


@pytest.fixture
def service():
    return ApprovalService(
        authorize_approver=lambda user, tool: user == "admin",
        default_ttl_seconds=300,
    )


@pytest.fixture
def approved_request(service):
    request = service.create_request(
        tool_name="order_query",
        arguments={"order_id": "ORDER-001"},
        requester_id="agent-001",
    )

    token = service.approve(
        request.id,
        approver_id="admin",
    )

    return request, token


def test_create_approval_request(service):
    request = service.create_request(
        tool_name="order_query",
        arguments={"order_id": "ORDER-001"},
        requester_id="agent-001",
    )

    assert request.status == "pending"
    assert request.tool_name == "order_query"
    assert request.requester_id == "agent-001"


def test_authorized_approver_can_approve(
    service,
    approved_request,
):
    request, token = approved_request

    assert request.status == "pending"
    assert isinstance(token, str)
    assert len(token) > 30

    assert service.get_request(request.id).status == "approved"


def test_unauthorized_approver_is_rejected(service):
    request = service.create_request(
        tool_name="order_query",
        arguments={"order_id": "ORDER-001"},
        requester_id="agent-001",
    )

    with pytest.raises(ApprovalPermissionError):
        service.approve(
            request.id,
            approver_id="guest",
        )


def test_approval_token_is_bound_to_tool(
    service,
    approved_request,
):
    _, token = approved_request

    with pytest.raises(ApprovalTokenError):
        service.consume(
            token,
            tool_name="different_tool",
            arguments={"order_id": "ORDER-001"},
        )


def test_approval_token_is_bound_to_arguments(
    service,
    approved_request,
):
    _, token = approved_request

    with pytest.raises(ApprovalTokenError):
        service.consume(
            token,
            tool_name="order_query",
            arguments={"order_id": "ORDER-999"},
        )


def test_approval_token_can_only_be_used_once(
    service,
    approved_request,
):
    _, token = approved_request

    service.consume(
        token,
        tool_name="order_query",
        arguments={"order_id": "ORDER-001"},
    )

    with pytest.raises(ApprovalTokenError):
        service.consume(
            token,
            tool_name="order_query",
            arguments={"order_id": "ORDER-001"},
        )


def test_rejected_request_cannot_be_approved(service):
    request = service.create_request(
        tool_name="order_query",
        arguments={"order_id": "ORDER-001"},
        requester_id="agent-001",
    )

    service.reject(
        request.id,
        approver_id="admin",
    )

    with pytest.raises(ApprovalStateError):
        service.approve(
            request.id,
            approver_id="admin",
        )


def test_approval_request_expires(service):
    request = service.create_request(
        tool_name="order_query",
        arguments={"order_id": "ORDER-001"},
        requester_id="agent-001",
        ttl_seconds=1,
    )

    from datetime import UTC, datetime, timedelta

    record = service._records[request.id]
    expired_at = datetime.now(UTC) - timedelta(seconds=1)

    record.request = type(request)(
        **{
            **request.__dict__,
            "expires_at": expired_at,
        }
    )

    with pytest.raises(ApprovalStateError):
        service.approve(
            request.id,
            approver_id="admin",
        )


def test_concurrent_token_consumption_only_succeeds_once(
    service,
    approved_request,
):
    _, token = approved_request

    def consume():
        try:
            service.consume(
                token,
                tool_name="order_query",
                arguments={"order_id": "ORDER-001"},
            )
            return "success"
        except ApprovalTokenError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: consume(), range(8)))

    assert outcomes.count("success") == 1
    assert outcomes.count("rejected") == 7
