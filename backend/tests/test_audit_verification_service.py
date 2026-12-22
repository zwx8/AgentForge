import pytest
from sqlalchemy import text

from backend.app.tools.audit_verification_service import (
    AuditVerificationService,
)


def test_service_runs_valid_verification_and_persists_history(
    session_factory,
):
    service = AuditVerificationService(
        session_factory=session_factory,
    )

    run = service.run(
        triggered_by="admin-001",
    )

    assert run.history_id
    assert run.result.valid is True
    assert run.result.checked_records == 0
    assert run.result.last_sequence == 0
    assert run.result.error_code is None

    assert run.started_at <= run.completed_at
    assert run.duration_ms >= 0

    history = service.get_history(run.history_id)

    assert history is not None
    assert history.status == "valid"
    assert history.triggered_by == "admin-001"
    assert history.checked_records == 0
    assert history.last_sequence == 0
    assert history.duration_ms == run.duration_ms


def test_service_persists_invalid_verification_result(
    session_factory,
):
    # Corrupt the stored chain state deliberately.
    # There are no audit records, so last_sequence must remain zero.
    with session_factory.begin() as session:
        session.execute(
            text(
                """
                UPDATE tool_approval_audit_chain_state
                SET last_sequence = 1
                WHERE id = 1
                """
            )
        )

    service = AuditVerificationService(
        session_factory=session_factory,
    )

    run = service.run(
        triggered_by="admin-002",
    )

    assert run.result.valid is False
    assert run.result.error_code == "chain_sequence_state_mismatch"

    history = service.get_history(run.history_id)

    assert history is not None
    assert history.status == "invalid"
    assert history.error_code == "chain_sequence_state_mismatch"
    assert history.triggered_by == "admin-002"


def test_service_lists_verification_history(
    session_factory,
):
    service = AuditVerificationService(
        session_factory=session_factory,
    )

    first = service.run(
        triggered_by="admin-001",
    )

    second = service.run(
        triggered_by="admin-002",
    )

    records, total = service.list_history(
        offset=0,
        limit=10,
    )

    assert total == 2
    assert len(records) == 2

    history_ids = {record.id for record in records}

    assert first.history_id in history_ids
    assert second.history_id in history_ids


def test_service_filters_history_by_status(
    session_factory,
):
    # First verification: valid.
    service = AuditVerificationService(
        session_factory=session_factory,
    )

    service.run(
        triggered_by="admin-001",
    )

    # Second verification: deliberately invalid.
    with session_factory.begin() as session:
        session.execute(
            text(
                """
                UPDATE tool_approval_audit_chain_state
                SET last_sequence = 1
                WHERE id = 1
                """
            )
        )

    service.run(
        triggered_by="admin-002",
    )

    records, total = service.list_history(
        status="invalid",
    )

    assert total == 1
    assert len(records) == 1
    assert records[0].status == "invalid"


def test_service_filters_history_by_triggered_by(
    session_factory,
):
    service = AuditVerificationService(
        session_factory=session_factory,
    )

    service.run(
        triggered_by="admin-001",
    )

    expected = service.run(
        triggered_by="admin-002",
    )

    records, total = service.list_history(
        triggered_by="admin-002",
    )

    assert total == 1
    assert len(records) == 1
    assert records[0].id == expected.history_id


def test_service_rejects_empty_triggered_by(
    session_factory,
):
    service = AuditVerificationService(
        session_factory=session_factory,
    )

    with pytest.raises(
        ValueError,
        match="triggered_by must contain 1 to 128 characters",
    ):
        service.run(
            triggered_by="",
        )


def test_service_rejects_triggered_by_longer_than_128_characters(
    session_factory,
):
    service = AuditVerificationService(
        session_factory=session_factory,
    )

    with pytest.raises(
        ValueError,
        match="triggered_by must contain 1 to 128 characters",
    ):
        service.run(
            triggered_by="a" * 129,
        )
