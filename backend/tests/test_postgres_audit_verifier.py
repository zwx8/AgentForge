from sqlalchemy import text

from backend.app.tools.audit_verifier import ApprovalAuditVerifier
from backend.app.tools.postgres_approval import (
    PostgreSQLApprovalService,
)


def build_approval_service(session_factory):
    """Create a PostgreSQL approval service for integration tests."""

    return PostgreSQLApprovalService(
        session_factory=session_factory,
        authorize_approver=lambda approver, tool: approver == "admin",
        default_ttl_seconds=300,
    )


def test_postgres_verifier_accepts_valid_audit_chain(
    postgres_session_factory,
):
    """PostgreSQL verifier accepts a valid audit chain."""

    service = build_approval_service(postgres_session_factory)

    request = service.create_request(
        tool_name="echo_tool",
        arguments={"value": "verify"},
        requester_id="agent-verifier-001",
    )

    token = service.approve(
        request.id,
        approver_id="admin",
    )

    service.consume(
        token,
        tool_name="echo_tool",
        arguments={"value": "verify"},
    )

    result = ApprovalAuditVerifier(postgres_session_factory).verify()

    assert result.valid is True
    assert result.checked_records == 3
    assert result.last_sequence == 3
    assert result.error_code is None


def test_postgres_verifier_detects_chain_state_tampering(
    postgres_engine,
    postgres_session_factory,
):
    """PostgreSQL verifier detects modified chain state."""

    service = build_approval_service(postgres_session_factory)

    request = service.create_request(
        tool_name="echo_tool",
        arguments={"value": "state"},
        requester_id="agent-verifier-002",
    )

    service.approve(
        request.id,
        approver_id="admin",
    )

    # Save the original state before simulating tampering.
    with postgres_engine.connect() as connection:
        original_state = (
            connection.execute(
                text("""
                SELECT last_sequence, last_hash
                FROM tool_approval_audit_chain_state
                WHERE id = 1
            """)
            )
            .mappings()
            .one()
        )

    try:
        # Simulate corruption.
        with postgres_engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE tool_approval_audit_chain_state
                    SET last_hash = :invalid_hash
                    WHERE id = 1
                """),
                {"invalid_hash": "f" * 64},
            )

        result = ApprovalAuditVerifier(postgres_session_factory).verify()

        assert result.valid is False
        assert result.error_code == "chain_hash_state_mismatch"

    finally:
        # Always restore the original state, even if assertions fail.
        with postgres_engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE tool_approval_audit_chain_state
                    SET last_sequence = :sequence,
                        last_hash = :original_hash
                    WHERE id = 1
                """),
                {
                    "sequence": original_state["last_sequence"],
                    "original_hash": original_state["last_hash"],
                },
            )
