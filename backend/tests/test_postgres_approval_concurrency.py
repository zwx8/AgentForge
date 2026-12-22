from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

from backend.app.models.tool_approval import (
    ToolApprovalRequestModel,
)
from backend.app.models.tool_approval_audit import (
    ToolApprovalAuditLogModel,
)
from backend.app.tools.approval import (
    ApprovalStateError,
    ApprovalTokenError,
)
from backend.app.tools.postgres_approval import (
    PostgreSQLApprovalService,
)


@pytest.fixture
def postgres_approval_service(postgres_engine):
    """Create an approval service using the real PostgreSQL database."""

    factory = sessionmaker(
        bind=postgres_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    return PostgreSQLApprovalService(
        session_factory=factory,
        authorize_approver=lambda approver, tool: approver == "admin",
        default_ttl_seconds=300,
    )


def test_postgres_concurrent_approval_only_one_succeeds(
    postgres_engine,
    postgres_approval_service,
):
    """Two administrators cannot approve the same request twice."""

    service = postgres_approval_service

    request = service.create_request(
        tool_name="echo_tool",
        arguments={"value": "concurrent"},
        requester_id="agent-concurrent-001",
    )

    barrier = Barrier(2)

    def approve():
        barrier.wait()

        try:
            service.approve(
                request.id,
                approver_id="admin",
            )
            return "approved"

        except ApprovalStateError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(approve) for _ in range(2)]

        results = [future.result(timeout=10) for future in futures]

    assert results.count("approved") == 1
    assert results.count("rejected") == 1

    with postgres_engine.connect() as connection:
        record_status = connection.execute(
            select(ToolApprovalRequestModel.status).where(ToolApprovalRequestModel.id == request.id)
        ).scalar_one()

        approved_events = connection.scalar(
            select(func.count())
            .select_from(ToolApprovalAuditLogModel)
            .where(
                ToolApprovalAuditLogModel.request_id == request.id,
                ToolApprovalAuditLogModel.event_type == "approval_approved",
            )
        )

    assert record_status == "approved"
    assert approved_events == 1


def test_postgres_concurrent_token_consumption_only_one_succeeds(
    postgres_engine,
    postgres_approval_service,
):
    """An approval token can only be consumed once concurrently."""

    service = postgres_approval_service

    request = service.create_request(
        tool_name="echo_tool",
        arguments={"value": "consume-once"},
        requester_id="agent-consumer-001",
    )

    token = service.approve(
        request.id,
        approver_id="admin",
    )

    barrier = Barrier(2)

    def consume():
        barrier.wait()

        try:
            service.consume(
                token,
                tool_name="echo_tool",
                arguments={"value": "consume-once"},
            )
            return "consumed"

        except ApprovalTokenError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(consume) for _ in range(2)]

        results = [future.result(timeout=10) for future in futures]

    assert results.count("consumed") == 1
    assert results.count("rejected") == 1

    with postgres_engine.connect() as connection:
        record = connection.execute(
            select(
                ToolApprovalRequestModel.status,
                ToolApprovalRequestModel.consumed_at,
            ).where(ToolApprovalRequestModel.id == request.id)
        ).one()

        consumed_events = connection.scalar(
            select(func.count())
            .select_from(ToolApprovalAuditLogModel)
            .where(
                ToolApprovalAuditLogModel.request_id == request.id,
                ToolApprovalAuditLogModel.event_type == "approval_consumed",
            )
        )

    assert record.status == "consumed"
    assert record.consumed_at is not None
    assert consumed_events == 1


def test_postgres_audit_log_rejects_update(
    postgres_engine,
    postgres_approval_service,
):
    """PostgreSQL must reject modifications to audit records."""

    request = postgres_approval_service.create_request(
        tool_name="echo_tool",
        arguments={"value": "immutable"},
        requester_id="agent-audit-001",
    )

    with pytest.raises(DBAPIError):
        with postgres_engine.begin() as connection:
            connection.execute(
                text(
                    """
                    UPDATE tool_approval_audit_logs
                    SET outcome = 'tampered'
                    WHERE request_id = :request_id
                    """
                ),
                {"request_id": request.id},
            )


def test_postgres_audit_log_rejects_delete(
    postgres_engine,
    postgres_approval_service,
):
    """PostgreSQL must reject deletion of audit records."""

    request = postgres_approval_service.create_request(
        tool_name="echo_tool",
        arguments={"value": "immutable-delete"},
        requester_id="agent-audit-002",
    )

    with pytest.raises(DBAPIError):
        with postgres_engine.begin() as connection:
            connection.execute(
                text(
                    """
                    DELETE FROM tool_approval_audit_logs
                    WHERE request_id = :request_id
                    """
                ),
                {"request_id": request.id},
            )
