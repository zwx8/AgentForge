from datetime import UTC, datetime, timedelta

from backend.app.models.tool_approval_audit import (
    ToolApprovalAuditChainStateModel,
    ToolApprovalAuditLogModel,
)
from backend.app.tools.audit_chain import (
    GENESIS_HASH,
    calculate_audit_hash,
)
from backend.app.tools.audit_verifier import ApprovalAuditVerifier


def append_audit_record(
    session_factory,
    *,
    sequence=1,
    previous_hash=GENESIS_HASH,
    event_id="test-event-001",
    created_at=None,
):
    """Insert a correctly hashed audit record."""

    created_at = created_at or datetime.now(UTC)

    with session_factory.begin() as session:
        state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )
        assert state is not None

        entry_hash = calculate_audit_hash(
            sequence=sequence,
            previous_hash=previous_hash,
            event_id=event_id,
            request_id="test-request-001",
            event_type="approval_created",
            actor_id="test-agent",
            tool_name="echo_tool",
            outcome="success",
            details={"value": "test"},
            created_at=created_at,
        )

        record = ToolApprovalAuditLogModel(
            id=event_id,
            request_id="test-request-001",
            event_type="approval_created",
            actor_id="test-agent",
            tool_name="echo_tool",
            outcome="success",
            details={"value": "test"},
            chain_sequence=sequence,
            previous_hash=previous_hash,
            entry_hash=entry_hash,
            created_at=created_at,
        )

        session.add(record)

        state.last_sequence = sequence
        state.last_hash = entry_hash
        state.updated_at = created_at

    return entry_hash


def test_verifier_accepts_empty_chain(session_factory):
    """An initialized empty audit chain is valid."""

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is True
    assert result.checked_records == 0
    assert result.last_sequence == 0
    assert result.last_hash == GENESIS_HASH
    assert result.error_code is None


def test_verifier_accepts_valid_chain(session_factory):
    """A valid multi-record audit chain passes verification."""

    first_hash = append_audit_record(
        session_factory,
        sequence=1,
        event_id="event-001",
    )

    append_audit_record(
        session_factory,
        sequence=2,
        previous_hash=first_hash,
        event_id="event-002",
        created_at=datetime.now(UTC) + timedelta(seconds=1),
    )

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is True
    assert result.checked_records == 2
    assert result.last_sequence == 2
    assert result.error_code is None


def test_verifier_detects_sequence_gap(session_factory):
    """Missing audit sequence numbers are detected."""

    append_audit_record(
        session_factory,
        sequence=2,
        event_id="event-002",
    )

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is False
    assert result.error_code == "sequence_mismatch"


def test_verifier_detects_previous_hash_mismatch(session_factory):
    """A broken link between audit records is detected."""

    append_audit_record(
        session_factory,
        sequence=1,
        event_id="event-001",
    )

    append_audit_record(
        session_factory,
        sequence=2,
        previous_hash="f" * 64,
        event_id="event-002",
    )

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is False
    assert result.error_code == "previous_hash_mismatch"


def test_verifier_detects_entry_hash_tampering(session_factory):
    """Modified audit hashes are detected."""

    append_audit_record(
        session_factory,
        sequence=1,
        event_id="event-001",
    )

    with session_factory.begin() as session:
        record = session.get(
            ToolApprovalAuditLogModel,
            "event-001",
        )
        assert record is not None
        record.entry_hash = "f" * 64

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is False
    assert result.error_code == "entry_hash_mismatch"


def test_verifier_detects_chain_sequence_state_mismatch(
    session_factory,
):
    """The stored chain sequence must match the actual records."""

    append_audit_record(
        session_factory,
        sequence=1,
        event_id="event-001",
    )

    with session_factory.begin() as session:
        state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )
        assert state is not None
        state.last_sequence = 2

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is False
    assert result.error_code == "chain_sequence_state_mismatch"


def test_verifier_detects_chain_hash_state_mismatch(
    session_factory,
):
    """The stored final hash must match the last audit record."""

    append_audit_record(
        session_factory,
        sequence=1,
        event_id="event-001",
    )

    with session_factory.begin() as session:
        state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )
        assert state is not None
        state.last_hash = "f" * 64

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is False
    assert result.error_code == "chain_hash_state_mismatch"


def test_verifier_detects_missing_chain_state(session_factory):
    """Verification fails when the singleton chain state is missing."""

    with session_factory.begin() as session:
        state = session.get(
            ToolApprovalAuditChainStateModel,
            1,
        )
        assert state is not None
        session.delete(state)

    result = ApprovalAuditVerifier(session_factory).verify()

    assert result.valid is False
    assert result.error_code == "chain_state_missing"
