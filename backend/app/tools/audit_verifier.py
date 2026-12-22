from dataclasses import dataclass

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


@dataclass(frozen=True, slots=True)
class AuditVerificationResult:
    """Result of verifying the complete approval audit hash chain."""

    valid: bool
    checked_records: int
    last_sequence: int
    last_hash: str
    error_code: str | None = None
    error_message: str | None = None


class ApprovalAuditVerifier:
    """Verify approval audit records and their global hash chain."""

    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    def verify(self) -> AuditVerificationResult:
        """Verify sequence continuity, record hashes and chain state."""

        with self._session_factory.begin() as session:
            # Acquire a shared lock on the chain state.
            # This prevents concurrent audit writers from changing
            # the chain while verification is in progress.
            chain_state = session.scalar(
                select(ToolApprovalAuditChainStateModel)
                .where(ToolApprovalAuditChainStateModel.id == 1)
                .with_for_update(read=True)
            )

            if chain_state is None:
                return AuditVerificationResult(
                    valid=False,
                    checked_records=0,
                    last_sequence=0,
                    last_hash=GENESIS_HASH,
                    error_code="chain_state_missing",
                    error_message="Audit chain state is not initialized.",
                )

            records = list(
                session.scalars(
                    select(ToolApprovalAuditLogModel).order_by(
                        ToolApprovalAuditLogModel.chain_sequence.asc()
                    )
                ).all()
            )

            previous_hash = GENESIS_HASH
            expected_sequence = 1

            for record in records:
                if record.chain_sequence != expected_sequence:
                    return AuditVerificationResult(
                        valid=False,
                        checked_records=expected_sequence - 1,
                        last_sequence=expected_sequence - 1,
                        last_hash=previous_hash,
                        error_code="sequence_mismatch",
                        error_message=(
                            "Audit chain sequence is not continuous. "
                            f"Expected {expected_sequence}, "
                            f"got {record.chain_sequence}."
                        ),
                    )

                if record.previous_hash != previous_hash:
                    return AuditVerificationResult(
                        valid=False,
                        checked_records=expected_sequence - 1,
                        last_sequence=expected_sequence - 1,
                        last_hash=previous_hash,
                        error_code="previous_hash_mismatch",
                        error_message=(
                            "Audit record previous_hash does not match "
                            f"the preceding entry at sequence {expected_sequence}."
                        ),
                    )

                calculated_hash = calculate_audit_hash(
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

                if record.entry_hash != calculated_hash:
                    return AuditVerificationResult(
                        valid=False,
                        checked_records=expected_sequence - 1,
                        last_sequence=expected_sequence - 1,
                        last_hash=previous_hash,
                        error_code="entry_hash_mismatch",
                        error_message=(
                            "Audit record hash verification failed "
                            f"at sequence {expected_sequence}."
                        ),
                    )

                previous_hash = record.entry_hash
                expected_sequence += 1

            verified_sequence = expected_sequence - 1

            if chain_state.last_sequence != verified_sequence:
                return AuditVerificationResult(
                    valid=False,
                    checked_records=verified_sequence,
                    last_sequence=verified_sequence,
                    last_hash=previous_hash,
                    error_code="chain_sequence_state_mismatch",
                    error_message=(
                        "Stored chain state sequence does not match "
                        "the verified audit records. "
                        f"Expected {verified_sequence}, "
                        f"got {chain_state.last_sequence}."
                    ),
                )

            if chain_state.last_hash != previous_hash:
                return AuditVerificationResult(
                    valid=False,
                    checked_records=verified_sequence,
                    last_sequence=verified_sequence,
                    last_hash=previous_hash,
                    error_code="chain_hash_state_mismatch",
                    error_message=(
                        "Stored chain state hash does not match the last verified audit record."
                    ),
                )

            return AuditVerificationResult(
                valid=True,
                checked_records=verified_sequence,
                last_sequence=verified_sequence,
                last_hash=previous_hash,
            )
