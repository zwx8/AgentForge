"""Add approval audit hash chain."""

import hashlib
import json
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

# 保留 Alembic 自动生成的 revision。
revision = "970a1a174c9d"
down_revision = "c4d8e21a9f30"
branch_labels = None
depends_on = None

GENESIS_HASH = "0" * 64


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)

    return value.isoformat(timespec="microseconds")


def _calculate_hash(
    *,
    sequence: int,
    previous_hash: str,
    event_id: str,
    request_id: str,
    event_type: str,
    actor_id: str,
    tool_name: str,
    outcome: str,
    details: dict,
    created_at: datetime,
) -> str:
    payload = {
        "sequence": sequence,
        "previous_hash": previous_hash,
        "id": event_id,
        "request_id": request_id,
        "event_type": event_type,
        "actor_id": actor_id,
        "tool_name": tool_name,
        "outcome": outcome,
        "details": details,
        "created_at": _timestamp(created_at),
    }

    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _create_immutable_trigger() -> None:
    op.execute(
        """
        CREATE OR REPLACE FUNCTION
        prevent_tool_approval_audit_mutation()
        RETURNS TRIGGER
        LANGUAGE plpgsql
        AS $$
        BEGIN
            RAISE EXCEPTION
                'Tool approval audit logs are immutable.'
                USING ERRCODE = '55000';
        END;
        $$;
        """
    )

    op.execute(
        """
        CREATE TRIGGER trg_tool_approval_audit_immutable
        BEFORE UPDATE OR DELETE
        ON tool_approval_audit_logs
        FOR EACH ROW
        EXECUTE FUNCTION
        prevent_tool_approval_audit_mutation();
        """
    )


def upgrade() -> None:
    # Temporarily remove the immutability trigger so existing
    # historical rows can receive their initial hash values.
    op.execute(
        """
        DROP TRIGGER trg_tool_approval_audit_immutable
        ON tool_approval_audit_logs;
        """
    )

    op.execute(
        """
        DROP FUNCTION prevent_tool_approval_audit_mutation();
        """
    )

    # Add nullable fields first for historical data migration.
    op.add_column(
        "tool_approval_audit_logs",
        sa.Column("chain_sequence", sa.BigInteger(), nullable=True),
    )

    op.add_column(
        "tool_approval_audit_logs",
        sa.Column("previous_hash", sa.String(64), nullable=True),
    )

    op.add_column(
        "tool_approval_audit_logs",
        sa.Column("entry_hash", sa.String(64), nullable=True),
    )

    bind = op.get_bind()

    rows = (
        bind.execute(
            sa.text(
                """
            SELECT
                id,
                request_id,
                event_type,
                actor_id,
                tool_name,
                outcome,
                details,
                created_at
            FROM tool_approval_audit_logs
            ORDER BY created_at ASC, id ASC
            """
            )
        )
        .mappings()
        .all()
    )

    previous_hash = GENESIS_HASH
    sequence = 0

    for row in rows:
        sequence += 1

        details = row["details"] or {}

        entry_hash = _calculate_hash(
            sequence=sequence,
            previous_hash=previous_hash,
            event_id=row["id"],
            request_id=row["request_id"],
            event_type=row["event_type"],
            actor_id=row["actor_id"],
            tool_name=row["tool_name"],
            outcome=row["outcome"],
            details=details,
            created_at=row["created_at"],
        )

        bind.execute(
            sa.text(
                """
                UPDATE tool_approval_audit_logs
                SET
                    chain_sequence = :sequence,
                    previous_hash = :previous_hash,
                    entry_hash = :entry_hash
                WHERE id = :event_id
                """
            ),
            {
                "sequence": sequence,
                "previous_hash": previous_hash,
                "entry_hash": entry_hash,
                "event_id": row["id"],
            },
        )

        previous_hash = entry_hash

    # New singleton table serializes concurrent audit writes.
    op.create_table(
        "tool_approval_audit_chain_state",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column(
            "last_sequence",
            sa.BigInteger(),
            nullable=False,
        ),
        sa.Column(
            "last_hash",
            sa.String(64),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "id = 1",
            name="ck_approval_audit_chain_singleton",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    bind.execute(
        sa.text(
            """
            INSERT INTO tool_approval_audit_chain_state
                (id, last_sequence, last_hash)
            VALUES
                (1, :sequence, :last_hash)
            """
        ),
        {
            "sequence": sequence,
            "last_hash": previous_hash,
        },
    )

    # Make the new audit fields mandatory.
    op.alter_column(
        "tool_approval_audit_logs",
        "chain_sequence",
        existing_type=sa.BigInteger(),
        nullable=False,
    )

    op.alter_column(
        "tool_approval_audit_logs",
        "previous_hash",
        existing_type=sa.String(64),
        nullable=False,
    )

    op.alter_column(
        "tool_approval_audit_logs",
        "entry_hash",
        existing_type=sa.String(64),
        nullable=False,
    )

    op.create_unique_constraint(
        "uq_approval_audit_chain_sequence",
        "tool_approval_audit_logs",
        ["chain_sequence"],
    )

    op.create_unique_constraint(
        "uq_approval_audit_entry_hash",
        "tool_approval_audit_logs",
        ["entry_hash"],
    )

    _create_immutable_trigger()


def downgrade() -> None:
    op.execute(
        """
        DROP TRIGGER trg_tool_approval_audit_immutable
        ON tool_approval_audit_logs;
        """
    )

    op.execute(
        """
        DROP FUNCTION prevent_tool_approval_audit_mutation();
        """
    )

    op.drop_table("tool_approval_audit_chain_state")

    op.drop_constraint(
        "uq_approval_audit_entry_hash",
        "tool_approval_audit_logs",
        type_="unique",
    )

    op.drop_constraint(
        "uq_approval_audit_chain_sequence",
        "tool_approval_audit_logs",
        type_="unique",
    )

    op.drop_column(
        "tool_approval_audit_logs",
        "entry_hash",
    )

    op.drop_column(
        "tool_approval_audit_logs",
        "previous_hash",
    )

    op.drop_column(
        "tool_approval_audit_logs",
        "chain_sequence",
    )

    _create_immutable_trigger()
