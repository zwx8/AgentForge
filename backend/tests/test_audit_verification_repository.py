from datetime import UTC, datetime, timedelta

import pytest

from backend.app.tools.audit_verification_repository import (
    AuditVerificationRepository,
)


def create_record(
    repository: AuditVerificationRepository,
    *,
    status: str = "valid",
    triggered_by: str = "admin",
    checked_records: int = 3,
    last_sequence: int = 3,
    last_hash: str = "a" * 64,
    completed_at: datetime | None = None,
):
    """Create a verification history record for testing."""

    completed = completed_at or datetime.now(UTC)
    started = completed - timedelta(milliseconds=20)

    return repository.create(
        status=status,
        checked_records=checked_records,
        last_sequence=last_sequence,
        last_hash=last_hash,
        triggered_by=triggered_by,
        started_at=started,
        completed_at=completed,
        duration_ms=20,
    )


def test_repository_creates_and_retrieves_history(session_factory):
    repository = AuditVerificationRepository(session_factory)

    created = create_record(repository)

    retrieved = repository.get(created.id)

    assert retrieved is not None
    assert retrieved.id == created.id
    assert retrieved.status == "valid"
    assert retrieved.checked_records == 3
    assert retrieved.last_sequence == 3
    assert retrieved.last_hash == "a" * 64
    assert retrieved.triggered_by == "admin"
    assert retrieved.duration_ms == 20


def test_repository_returns_none_for_unknown_history(session_factory):
    repository = AuditVerificationRepository(session_factory)

    result = repository.get("nonexistent-verification")

    assert result is None


def test_repository_paginates_history(session_factory):
    repository = AuditVerificationRepository(session_factory)

    base_time = datetime.now(UTC)

    first = create_record(
        repository,
        completed_at=base_time,
    )
    second = create_record(
        repository,
        completed_at=base_time + timedelta(seconds=1),
    )
    third = create_record(
        repository,
        completed_at=base_time + timedelta(seconds=2),
    )

    records, total = repository.list(
        offset=0,
        limit=2,
    )

    assert total == 3
    assert len(records) == 2

    assert records[0].id == third.id
    assert records[1].id == second.id

    # Verify the second page.
    records, total = repository.list(
        offset=2,
        limit=2,
    )

    assert total == 3
    assert len(records) == 1
    assert records[0].id == first.id


def test_repository_filters_by_status(session_factory):
    repository = AuditVerificationRepository(session_factory)

    create_record(repository, status="valid")
    invalid_record = create_record(
        repository,
        status="invalid",
    )

    records, total = repository.list(
        status="invalid",
    )

    assert total == 1
    assert len(records) == 1
    assert records[0].id == invalid_record.id


def test_repository_filters_by_triggered_by(session_factory):
    repository = AuditVerificationRepository(session_factory)

    create_record(
        repository,
        triggered_by="admin-001",
    )
    expected = create_record(
        repository,
        triggered_by="admin-002",
    )

    records, total = repository.list(
        triggered_by="admin-002",
    )

    assert total == 1
    assert records[0].id == expected.id


def test_repository_filters_by_status_and_triggered_by(session_factory):
    repository = AuditVerificationRepository(session_factory)

    create_record(
        repository,
        status="valid",
        triggered_by="admin-001",
    )
    expected = create_record(
        repository,
        status="invalid",
        triggered_by="admin-002",
    )

    records, total = repository.list(
        status="invalid",
        triggered_by="admin-002",
    )

    assert total == 1
    assert records[0].id == expected.id


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"offset": -1}, "offset cannot be negative"),
        ({"limit": 0}, "limit must be between 1 and 100"),
        ({"limit": 101}, "limit must be between 1 and 100"),
        ({"status": "unknown"}, "Invalid verification status"),
    ],
)
def test_repository_rejects_invalid_list_parameters(
    session_factory,
    kwargs,
    message,
):
    repository = AuditVerificationRepository(session_factory)

    with pytest.raises(ValueError, match=message):
        repository.list(**kwargs)


def test_repository_rejects_invalid_status(session_factory):
    repository = AuditVerificationRepository(session_factory)

    with pytest.raises(ValueError, match="status must be"):
        create_record(repository, status="unknown")


def test_repository_rejects_negative_counters(session_factory):
    repository = AuditVerificationRepository(session_factory)

    with pytest.raises(ValueError, match="counters cannot be negative"):
        repository.create(
            status="valid",
            checked_records=-1,
            last_sequence=0,
            last_hash="a" * 64,
            triggered_by="admin",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            duration_ms=0,
        )


def test_repository_rejects_negative_duration(session_factory):
    repository = AuditVerificationRepository(session_factory)

    with pytest.raises(ValueError, match="duration_ms cannot be negative"):
        repository.create(
            status="valid",
            checked_records=0,
            last_sequence=0,
            last_hash="0" * 64,
            triggered_by="admin",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            duration_ms=-1,
        )
