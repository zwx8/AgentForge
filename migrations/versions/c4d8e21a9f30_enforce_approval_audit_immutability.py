"""Enforce immutable tool approval audit logs.

Revision ID: c4d8e21a9f30
Revises: b9938f702de5
"""

from collections.abc import Sequence

from alembic import op

revision: str = "c4d8e21a9f30"
down_revision: str | None = "b9938f702de5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Reject all UPDATE and DELETE operations at database level.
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


def downgrade() -> None:
    op.execute(
        """
        DROP TRIGGER IF EXISTS
        trg_tool_approval_audit_immutable
        ON tool_approval_audit_logs;
        """
    )

    op.execute(
        """
        DROP FUNCTION IF EXISTS
        prevent_tool_approval_audit_mutation();
        """
    )
