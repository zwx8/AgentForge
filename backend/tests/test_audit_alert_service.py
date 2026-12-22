from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session, sessionmaker

from backend.app.tools.audit_alert_service import AuditAlertService
from backend.app.tools.audit_verification_repository import (
    AuditVerificationRepository,
)
from backend.app.tools.audit_verification_service import AuditVerificationRun
from backend.app.tools.audit_verifier import AuditVerificationResult


@pytest.fixture
def alert_service(
    session_factory: sessionmaker[Session],
) -> AuditAlertService:
    return AuditAlertService(session_factory=session_factory)


@pytest.fixture
def verification_factory(
    session_factory: sessionmaker[Session],
):
    """Create persisted verification histories for alert tests."""

    repository = AuditVerificationRepository(session_factory)

    def create_verification(
        *,
        valid: bool = False,
        error_code: str | None = "entry_hash_mismatch",
        error_message: str | None = "Audit record hash verification failed.",
    ) -> AuditVerificationRun:
        started_at = datetime.now(UTC)
        completed_at = started_at + timedelta(milliseconds=10)

        result = AuditVerificationResult(
            valid=valid,
            checked_records=3,
            last_sequence=3,
            last_hash="a" * 64,
            error_code=None if valid else error_code,
            error_message=None if valid else error_message,
        )

        history = repository.create(
            status="valid" if valid else "invalid",
            checked_records=3,
            last_sequence=3,
            last_hash="a" * 64,
            triggered_by="test",
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=10,
            error_code=None if valid else error_code,
            error_message=None if valid else error_message,
        )

        return AuditVerificationRun(
            history_id=history.id,
            result=result,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=10,
        )

    return create_verification


def test_valid_verification_does_not_create_alert(
    alert_service,
    verification_factory,
):
    verification = verification_factory(valid=True)

    alert = alert_service.process_verification(verification)

    assert alert is None

    alerts, total = alert_service.list_alerts()

    assert alerts == []
    assert total == 0


def test_first_invalid_verification_creates_alert(
    alert_service,
    verification_factory,
):
    verification = verification_factory()

    alert = alert_service.process_verification(verification)

    assert alert is not None
    assert alert.status == "open"
    assert alert.severity == "critical"
    assert alert.error_code == "entry_hash_mismatch"
    assert alert.occurrence_count == 1
    assert alert.first_verification_id == verification.history_id
    assert alert.last_verification_id == verification.history_id


def test_repeated_error_increments_occurrence_count(
    alert_service,
    verification_factory,
):
    first_verification = verification_factory()
    second_verification = verification_factory()

    first_alert = alert_service.process_verification(first_verification)

    second_alert = alert_service.process_verification(second_verification)

    assert first_alert is not None
    assert second_alert is not None

    assert first_alert.id == second_alert.id
    assert second_alert.occurrence_count == 2
    assert second_alert.first_verification_id == first_verification.history_id
    assert second_alert.last_verification_id == second_verification.history_id


def test_different_error_codes_create_separate_alerts(
    alert_service,
    verification_factory,
):
    first_verification = verification_factory(error_code="entry_hash_mismatch")

    second_verification = verification_factory(error_code="sequence_mismatch")

    first_alert = alert_service.process_verification(first_verification)

    second_alert = alert_service.process_verification(second_verification)

    assert first_alert is not None
    assert second_alert is not None

    assert first_alert.id != second_alert.id
    assert first_alert.fingerprint != second_alert.fingerprint

    alerts, total = alert_service.list_alerts()

    assert total == 2
    assert len(alerts) == 2


def test_resolved_alert_is_reopened_when_error_occurs_again(
    alert_service,
    verification_factory,
):
    first_verification = verification_factory()

    first_alert = alert_service.process_verification(first_verification)

    assert first_alert is not None

    resolved = alert_service.resolve(
        first_alert.id,
        resolved_by="admin",
    )

    assert resolved is not None
    assert resolved.status == "resolved"

    second_verification = verification_factory()

    reopened = alert_service.process_verification(second_verification)

    assert reopened is not None
    assert reopened.id == first_alert.id
    assert reopened.status == "open"
    assert reopened.occurrence_count == 2
    assert reopened.resolved_by is None
    assert reopened.resolved_at is None
    assert reopened.acknowledged_by is None
    assert reopened.acknowledged_at is None


@pytest.mark.parametrize(
    "error_code",
    [
        "chain_state_missing",
        "sequence_mismatch",
        "previous_hash_mismatch",
        "entry_hash_mismatch",
        "chain_sequence_state_mismatch",
        "chain_hash_state_mismatch",
    ],
)
def test_critical_errors_are_classified_correctly(
    alert_service,
    error_code,
):
    severity = alert_service.classify_severity(error_code)

    assert severity == "critical"


def test_unknown_error_is_classified_as_warning(
    alert_service,
):
    severity = alert_service.classify_severity("unknown_audit_error")

    assert severity == "warning"


def test_same_error_code_generates_same_fingerprint(
    alert_service,
):
    first = alert_service.generate_fingerprint("entry_hash_mismatch")

    second = alert_service.generate_fingerprint("entry_hash_mismatch")

    assert first == second
    assert len(first) == 64


def test_different_error_codes_generate_different_fingerprints(
    alert_service,
):
    first = alert_service.generate_fingerprint("entry_hash_mismatch")

    second = alert_service.generate_fingerprint("sequence_mismatch")

    assert first != second


def test_fingerprint_normalizes_error_code(
    alert_service,
):
    first = alert_service.generate_fingerprint("ENTRY_HASH_MISMATCH")

    second = alert_service.generate_fingerprint("entry_hash_mismatch")

    assert first == second


def test_generate_fingerprint_rejects_empty_error_code(
    alert_service,
):
    with pytest.raises(ValueError, match="error_code cannot be empty"):
        alert_service.generate_fingerprint("   ")


def test_service_can_acknowledge_alert(
    alert_service,
    verification_factory,
):
    verification = verification_factory()

    alert = alert_service.process_verification(verification)

    assert alert is not None

    acknowledged = alert_service.acknowledge(
        alert.id,
        acknowledged_by="admin",
    )

    assert acknowledged is not None
    assert acknowledged.status == "acknowledged"
    assert acknowledged.acknowledged_by == "admin"
    assert acknowledged.acknowledged_at is not None


def test_service_can_resolve_alert(
    alert_service,
    verification_factory,
):
    verification = verification_factory()

    alert = alert_service.process_verification(verification)

    assert alert is not None

    resolved = alert_service.resolve(
        alert.id,
        resolved_by="admin",
    )

    assert resolved is not None
    assert resolved.status == "resolved"
    assert resolved.resolved_by == "admin"
    assert resolved.resolved_at is not None


def test_service_returns_none_for_unknown_alert(
    alert_service,
):
    result = alert_service.get_alert("non-existent-alert")

    assert result is None


def test_service_lists_alerts_with_filters(
    alert_service,
    verification_factory,
):
    first = verification_factory(error_code="entry_hash_mismatch")

    second = verification_factory(error_code="unknown_audit_error")

    alert_service.process_verification(first)
    alert_service.process_verification(second)

    alerts, total = alert_service.list_alerts(severity="critical")

    assert total == 1
    assert len(alerts) == 1
    assert alerts[0].severity == "critical"


def test_valid_verification_resolves_open_alert(
    alert_service,
    verification_factory,
):
    """A valid verification automatically resolves an open alert."""

    invalid_verification = verification_factory()
    alert = alert_service.process_verification(invalid_verification)

    assert alert is not None
    assert alert.status == "open"

    valid_verification = verification_factory(valid=True)

    result = alert_service.process_verification(valid_verification)

    assert result is None

    resolved = alert_service.get_alert(alert.id)

    assert resolved is not None
    assert resolved.status == "resolved"
    assert resolved.resolved_by == "system:audit-recovery"
    assert resolved.resolved_at == valid_verification.completed_at.replace(tzinfo=None)


def test_valid_verification_resolves_acknowledged_alert(
    alert_service,
    verification_factory,
):
    """A valid verification automatically resolves an acknowledged alert."""

    verification = verification_factory()
    alert = alert_service.process_verification(verification)

    assert alert is not None

    acknowledged = alert_service.acknowledge(
        alert.id,
        acknowledged_by="admin",
    )

    assert acknowledged is not None
    assert acknowledged.status == "acknowledged"

    valid_verification = verification_factory(valid=True)

    alert_service.process_verification(valid_verification)

    resolved = alert_service.get_alert(alert.id)

    assert resolved is not None
    assert resolved.status == "resolved"
    assert resolved.resolved_by == "system:audit-recovery"


def test_valid_verification_does_not_modify_resolved_alert(
    alert_service,
    verification_factory,
):
    """A valid verification leaves an already resolved alert unchanged."""

    verification = verification_factory()
    alert = alert_service.process_verification(verification)

    assert alert is not None

    manually_resolved = alert_service.resolve(
        alert.id,
        resolved_by="admin",
    )

    assert manually_resolved is not None

    original_resolved_at = manually_resolved.resolved_at
    original_resolved_by = manually_resolved.resolved_by

    valid_verification = verification_factory(valid=True)

    alert_service.process_verification(valid_verification)

    resolved = alert_service.get_alert(alert.id)

    assert resolved is not None
    assert resolved.status == "resolved"
    assert resolved.resolved_by == original_resolved_by
    assert resolved.resolved_at == original_resolved_at.replace(tzinfo=None)


def test_valid_verification_resolves_multiple_active_alerts(
    alert_service,
    verification_factory,
):
    """A valid verification resolves all active alerts."""

    first = verification_factory(
        error_code="entry_hash_mismatch",
    )
    second = verification_factory(
        error_code="sequence_mismatch",
    )

    first_alert = alert_service.process_verification(first)
    second_alert = alert_service.process_verification(second)

    assert first_alert is not None
    assert second_alert is not None

    acknowledged = alert_service.acknowledge(
        second_alert.id,
        acknowledged_by="admin",
    )

    assert acknowledged is not None

    valid_verification = verification_factory(valid=True)

    alert_service.process_verification(valid_verification)

    resolved_first = alert_service.get_alert(first_alert.id)
    resolved_second = alert_service.get_alert(second_alert.id)

    assert resolved_first is not None
    assert resolved_second is not None

    assert resolved_first.status == "resolved"
    assert resolved_second.status == "resolved"

    assert resolved_first.resolved_by == "system:audit-recovery"
    assert resolved_second.resolved_by == "system:audit-recovery"


def test_valid_verification_with_no_active_alerts_succeeds(
    alert_service,
    verification_factory,
):
    """A valid verification succeeds when no active alerts exist."""

    verification = verification_factory(valid=True)

    result = alert_service.process_verification(verification)

    assert result is None

    alerts, total = alert_service.list_alerts()

    assert total == 0
    assert alerts == []


def test_alert_reopens_when_error_returns_after_automatic_recovery(
    alert_service,
    verification_factory,
):
    """An automatically resolved alert reopens when the error returns."""

    first_verification = verification_factory()

    first_alert = alert_service.process_verification(first_verification)

    assert first_alert is not None

    recovery_verification = verification_factory(valid=True)

    alert_service.process_verification(recovery_verification)

    resolved = alert_service.get_alert(first_alert.id)

    assert resolved is not None
    assert resolved.status == "resolved"
    assert resolved.resolved_by == "system:audit-recovery"

    second_verification = verification_factory()

    reopened = alert_service.process_verification(second_verification)

    assert reopened is not None
    assert reopened.id == first_alert.id
    assert reopened.status == "open"
    assert reopened.occurrence_count == 2

    assert reopened.resolved_by is None
    assert reopened.resolved_at is None
    assert reopened.acknowledged_by is None
    assert reopened.acknowledged_at is None
