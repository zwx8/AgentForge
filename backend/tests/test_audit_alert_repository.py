from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.exc import IntegrityError

from backend.app.tools.audit_alert_repository import AuditAlertRepository


@pytest.fixture
def repository(session_factory):
    return AuditAlertRepository(session_factory)


@pytest.fixture
def alert_data():
    now = datetime.now(UTC)

    return {
        "fingerprint": "a" * 64,
        "severity": "critical",
        "error_code": "AUDIT_HASH_MISMATCH",
        "message": "Audit hash chain verification failed.",
        "first_seen_at": now,
        "last_seen_at": now,
    }


def test_repository_creates_and_retrieves_alert(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    assert alert.id
    assert alert.status == "open"
    assert alert.occurrence_count == 1

    retrieved = repository.get(alert.id)

    assert retrieved is not None
    assert retrieved.fingerprint == alert_data["fingerprint"]


def test_repository_gets_alert_by_fingerprint(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    retrieved = repository.get_by_fingerprint(alert_data["fingerprint"])

    assert retrieved is not None
    assert retrieved.id == alert.id


def test_repository_returns_none_for_unknown_alert(repository):
    assert repository.get("unknown-id") is None
    assert repository.get_by_fingerprint("unknown") is None


def test_repository_rejects_duplicate_fingerprint(
    repository,
    alert_data,
):
    repository.create(**alert_data)

    with pytest.raises(IntegrityError):
        repository.create(**alert_data)


def test_repository_paginates_alerts(
    repository,
    alert_data,
):
    for index in range(3):
        data = alert_data.copy()
        data["fingerprint"] = str(index) * 64
        repository.create(**data)

    records, total = repository.list(limit=2)

    assert total == 3
    assert len(records) == 2


def test_repository_filters_by_status(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    repository.acknowledge(
        alert.id,
        acknowledged_by="admin",
    )

    records, total = repository.list(status="acknowledged")

    assert total == 1
    assert records[0].id == alert.id


def test_repository_filters_by_severity(
    repository,
    alert_data,
):
    repository.create(**alert_data)

    records, total = repository.list(severity="critical")

    assert total == 1
    assert records[0].severity == "critical"


def test_repository_updates_occurrence(
    repository,
    alert_data,
):
    repository.create(**alert_data)

    new_time = datetime.now(UTC) + timedelta(minutes=1)

    updated = repository.update_occurrence(
        alert_data["fingerprint"],
        last_seen_at=new_time,
        last_verification_id=None,
        message="Audit chain still invalid.",
        severity="critical",
    )

    assert updated is not None
    assert updated.occurrence_count == 2
    assert updated.last_seen_at.replace(tzinfo=UTC) == new_time
    assert updated.message == "Audit chain still invalid."


def test_repository_updates_unknown_occurrence(repository):
    result = repository.update_occurrence(
        "unknown",
        last_seen_at=datetime.now(UTC),
        last_verification_id=None,
        message="Unknown alert",
        severity="critical",
    )

    assert result is None


def test_repository_acknowledges_alert(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    result = repository.acknowledge(
        alert.id,
        acknowledged_by="admin",
    )

    assert result is not None
    assert result.status == "acknowledged"
    assert result.acknowledged_by == "admin"
    assert result.acknowledged_at is not None


def test_repository_resolves_alert(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    result = repository.resolve(
        alert.id,
        resolved_by="admin",
    )

    assert result is not None
    assert result.status == "resolved"
    assert result.resolved_by == "admin"
    assert result.resolved_at is not None


def test_repository_rejects_acknowledging_twice(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    repository.acknowledge(
        alert.id,
        acknowledged_by="admin",
    )

    with pytest.raises(ValueError):
        repository.acknowledge(
            alert.id,
            acknowledged_by="admin",
        )


def test_repository_rejects_resolving_twice(
    repository,
    alert_data,
):
    alert = repository.create(**alert_data)

    repository.resolve(
        alert.id,
        resolved_by="admin",
    )

    with pytest.raises(ValueError):
        repository.resolve(
            alert.id,
            resolved_by="admin",
        )


def test_repository_rejects_invalid_status(
    repository,
):
    with pytest.raises(ValueError):
        repository.list(status="invalid")


def test_repository_rejects_invalid_severity(
    repository,
):
    with pytest.raises(ValueError):
        repository.list(severity="unknown")


def test_repository_rejects_invalid_pagination(
    repository,
):
    with pytest.raises(ValueError):
        repository.list(offset=-1)

    with pytest.raises(ValueError):
        repository.list(limit=101)
