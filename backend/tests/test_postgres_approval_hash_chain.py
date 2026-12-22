from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.app.models.tool_approval_audit import (
    ToolApprovalAuditChainStateModel,
    ToolApprovalAuditLogModel,
)
from backend.app.tools.audit_chain import (
    GENESIS_HASH,
    calculate_audit_hash,
)
from backend.app.tools.postgres_approval import (
    PostgreSQLApprovalService,
)


def test_postgres_audit_hash_chain_is_valid(
    postgres_engine,
):
    """Verify that all audit records form a valid hash chain."""

    factory = sessionmaker(
        bind=postgres_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    service = PostgreSQLApprovalService(
        session_factory=factory,
        authorize_approver=lambda approver, tool: approver == "admin",
        default_ttl_seconds=300,
    )

    request = service.create_request(
        tool_name="echo_tool",
        arguments={"value": "hash-chain"},
        requester_id="agent-hash-001",
    )

    token = service.approve(
        request.id,
        approver_id="admin",
    )

    service.consume(
        token,
        tool_name="echo_tool",
        arguments={"value": "hash-chain"},
    )

    with factory() as session:
        records = list(
            session.scalars(
                select(ToolApprovalAuditLogModel).order_by(ToolApprovalAuditLogModel.chain_sequence)
            ).all()
        )

        state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )

        assert state is not None

        previous_hash = GENESIS_HASH

        for expected_sequence, record in enumerate(
            records,
            start=1,
        ):
            assert record.chain_sequence == expected_sequence
            assert record.previous_hash == previous_hash

            expected_hash = calculate_audit_hash(
                sequence=record.chain_sequence,
                previous_hash=record.previous_hash,
                event_id=record.id,
                request_id=record.request_id,
                event_type=record.event_type,
                actor_id=record.actor_id,
                tool_name=record.tool_name,
                outcome=record.outcome,
                details=record.details,
                created_at=record.created_at,
            )

            assert record.entry_hash == expected_hash

            previous_hash = record.entry_hash

        assert state.last_sequence == len(records)
        assert state.last_hash == previous_hash

        request_events = [record for record in records if record.request_id == request.id]

        assert [record.event_type for record in request_events] == [
            "approval_created",
            "approval_approved",
            "approval_consumed",
        ]
