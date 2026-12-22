from threading import Event, Thread

import pytest
from sqlalchemy.orm import Session, sessionmaker

from backend.app.tools.audit_scheduler import AuditVerificationScheduler


@pytest.mark.postgres
def test_postgres_two_scheduler_instances_only_one_acquires_lock(
    postgres_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two scheduler instances cannot execute verification simultaneously."""

    scheduler_a = AuditVerificationScheduler(
        session_factory=postgres_session_factory,
    )

    scheduler_b = AuditVerificationScheduler(
        session_factory=postgres_session_factory,
    )

    verification_started = Event()
    release_verification = Event()
    results: list[bool] = []

    def blocking_verification() -> bool:
        verification_started.set()

        if not release_verification.wait(timeout=10):
            raise TimeoutError("Verification release timed out.")

        return True

    def unexpected_verification() -> bool:
        pytest.fail("Second scheduler must not execute verification.")

    monkeypatch.setattr(
        scheduler_a,
        "_execute_verification",
        blocking_verification,
    )

    monkeypatch.setattr(
        scheduler_b,
        "_execute_verification",
        unexpected_verification,
    )

    worker = Thread(
        target=lambda: results.append(scheduler_a.run_once()),
        daemon=True,
    )

    worker.start()

    try:
        assert verification_started.wait(timeout=5)

        # Scheduler B must fail to acquire the PostgreSQL advisory lock.
        assert scheduler_b.run_once() is False

    finally:
        release_verification.set()
        worker.join(timeout=10)

    assert not worker.is_alive()
    assert results == [True]


@pytest.mark.postgres
def test_postgres_scheduler_releases_lock_after_exception(
    postgres_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The PostgreSQL advisory lock is released after verification fails."""

    scheduler_a = AuditVerificationScheduler(
        session_factory=postgres_session_factory,
    )

    scheduler_b = AuditVerificationScheduler(
        session_factory=postgres_session_factory,
    )

    def failing_verification() -> bool:
        raise RuntimeError("Simulated verification failure.")

    monkeypatch.setattr(
        scheduler_a,
        "_execute_verification",
        failing_verification,
    )

    monkeypatch.setattr(
        scheduler_b,
        "_execute_verification",
        lambda: True,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated verification failure",
    ):
        scheduler_a.run_once()

    # Scheduler B must acquire the lock after scheduler A fails.
    assert scheduler_b.run_once() is True
