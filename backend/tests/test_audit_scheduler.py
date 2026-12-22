import pytest
from sqlalchemy.orm import Session, sessionmaker

from backend.app.tools.audit_scheduler import AuditVerificationScheduler
from backend.app.tools.audit_verification_service import (
    AuditVerificationService,
)


def test_scheduler_runs_and_persists_history(
    session_factory: sessionmaker[Session],
) -> None:
    scheduler = AuditVerificationScheduler(
        session_factory=session_factory,
        interval_seconds=300,
    )

    assert scheduler.run_once() is True

    service = AuditVerificationService(
        session_factory=session_factory,
    )

    records, total = service.list_history(
        triggered_by="scheduled",
    )

    assert total == 1
    assert len(records) == 1
    assert records[0].triggered_by == "scheduled"
    assert records[0].status == "valid"


def test_scheduler_prevents_local_duplicate_execution(
    session_factory: sessionmaker[Session],
) -> None:
    scheduler = AuditVerificationScheduler(
        session_factory=session_factory,
    )

    assert scheduler._local_lock.acquire(blocking=False)

    try:
        assert scheduler.run_once() is False
    finally:
        scheduler._local_lock.release()


def test_scheduler_rejects_invalid_interval(
    session_factory: sessionmaker[Session],
) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        AuditVerificationScheduler(
            session_factory=session_factory,
            interval_seconds=0,
        )


def test_scheduler_start_and_stop(
    session_factory: sessionmaker[Session],
) -> None:
    scheduler = AuditVerificationScheduler(
        session_factory=session_factory,
        interval_seconds=300,
    )

    scheduler.start()
    assert scheduler._thread is not None
    assert scheduler._thread.is_alive()

    scheduler.stop()

    assert not scheduler._thread.is_alive()


def test_scheduler_processes_valid_verification_with_alert_service(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid scheduled verification is passed to the alert service."""
    scheduler = AuditVerificationScheduler(
        session_factory=session_factory,
        interval_seconds=300,
    )

    processed_runs = []

    def capture_verification(run):
        processed_runs.append(run)
        return None

    monkeypatch.setattr(
        scheduler._alert_service,
        "process_verification",
        capture_verification,
    )

    assert scheduler.run_once() is True

    assert len(processed_runs) == 1
    assert processed_runs[0].result.valid is True


def test_scheduler_processes_invalid_verification_with_alert_service(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid scheduled verification is passed to the alert service."""
    from types import SimpleNamespace

    scheduler = AuditVerificationScheduler(
        session_factory=session_factory,
        interval_seconds=300,
    )

    fake_run = SimpleNamespace(
        history_id="test-invalid-verification",
        duration_ms=10,
        result=SimpleNamespace(
            valid=False,
            checked_records=1,
            last_sequence=1,
            last_hash="a" * 64,
            error_code="AUDIT_HASH_MISMATCH",
            error_message="Audit hash mismatch.",
        ),
    )

    processed_runs = []

    monkeypatch.setattr(
        scheduler._service,
        "run",
        lambda *, triggered_by: fake_run,
    )

    def capture_verification(run):
        processed_runs.append(run)
        return None

    monkeypatch.setattr(
        scheduler._alert_service,
        "process_verification",
        capture_verification,
    )

    assert scheduler.run_once() is True

    assert len(processed_runs) == 1
    assert processed_runs[0].result.valid is False
    assert processed_runs[0].result.error_code == "AUDIT_HASH_MISMATCH"
