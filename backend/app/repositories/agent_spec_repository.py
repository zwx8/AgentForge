from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from backend.app.models.agent_spec import AgentSpecModel, AgentSpecVersionModel
from backend.app.schemas.agent_spec import (
    AgentSpecDefinition,
    AgentSpecRecord,
    AgentSpecVersionRecord,
    AgentSpecVersionSummary,
)


class DuplicateAgentSpecNameError(Exception):
    """Raised when an AgentSpec name is already in use."""


class VersionConflictError(Exception):
    """Raised when the caller edits a stale version of an AgentSpec."""


def _is_duplicate_agent_spec_name(exc: IntegrityError) -> bool:
    """
    Identify only the unique constraint violation on agent_specs.name.

    Supports PostgreSQL constraint diagnostics and SQLite error messages.
    Other integrity errors must retain their original exception type.
    """
    original = exc.orig
    diagnostic = getattr(original, "diag", None)
    constraint_name = getattr(diagnostic, "constraint_name", None)

    if constraint_name == "agent_specs_name_key":
        return True

    return "UNIQUE constraint failed: agent_specs.name" in str(original)


class AgentSpecRepository(Protocol):
    def create(self, spec: AgentSpecDefinition) -> AgentSpecRecord: ...

    def get_by_id(self, spec_id: UUID) -> AgentSpecRecord | None: ...

    def list_all(self) -> list[AgentSpecRecord]: ...

    def update(
        self,
        spec_id: UUID,
        expected_version: int,
        spec: AgentSpecDefinition,
        change_summary: str,
    ) -> AgentSpecRecord | None: ...

    def list_versions(self, spec_id: UUID) -> list[AgentSpecVersionSummary] | None: ...

    def get_version(self, spec_id: UUID, version: int) -> AgentSpecVersionRecord | None: ...

    def rollback(
        self,
        spec_id: UUID,
        expected_version: int,
        target_version: int,
    ) -> AgentSpecRecord | None: ...


class SQLAlchemyAgentSpecRepository:
    """
    PostgreSQL-backed repository.

    AgentSpecVersion rows are immutable snapshots.
    Each update and rollback creates a new version.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    @staticmethod
    def _to_record(
        agent: AgentSpecModel,
        version: AgentSpecVersionModel,
    ) -> AgentSpecRecord:
        return AgentSpecRecord(
            id=agent.id,
            created_at=agent.created_at,
            updated_at=agent.updated_at,
            current_version=agent.current_version,
            spec=AgentSpecDefinition.model_validate(version.spec),
        )

    @staticmethod
    def _to_version_record(
        version: AgentSpecVersionModel,
    ) -> AgentSpecVersionRecord:
        return AgentSpecVersionRecord(
            agent_spec_id=version.agent_spec_id,
            version=version.version,
            created_at=version.created_at,
            change_summary=version.change_summary,
            spec=AgentSpecDefinition.model_validate(version.spec),
        )

    def create(self, spec: AgentSpecDefinition) -> AgentSpecRecord:
        try:
            with self._session.begin():
                agent = AgentSpecModel(
                    name=spec.name,
                    current_version=1,
                )
                self._session.add(agent)
                self._session.flush()

                first_version = AgentSpecVersionModel(
                    agent_spec_id=agent.id,
                    version=1,
                    spec=spec.model_dump(mode="json"),
                    change_summary="Initial creation",
                )
                self._session.add(first_version)
                self._session.flush()

                agent_id = agent.id

        except IntegrityError as exc:
            if _is_duplicate_agent_spec_name(exc):
                raise DuplicateAgentSpecNameError(spec.name) from exc
            raise

        record = self.get_by_id(agent_id)
        assert record is not None
        return record

    def get_by_id(self, spec_id: UUID) -> AgentSpecRecord | None:
        statement = (
            select(AgentSpecModel)
            .where(AgentSpecModel.id == spec_id)
            .options(selectinload(AgentSpecModel.versions))
        )

        agent = self._session.scalar(statement)

        if agent is None:
            return None

        current = next(
            (item for item in agent.versions if item.version == agent.current_version),
            None,
        )

        if current is None:
            raise RuntimeError(f"AgentSpec {spec_id} has no current version row.")

        return self._to_record(agent, current)

    def list_all(self) -> list[AgentSpecRecord]:
        statement = select(AgentSpecModel).options(selectinload(AgentSpecModel.versions))

        agents = self._session.scalars(statement.order_by(AgentSpecModel.created_at.desc())).all()

        records: list[AgentSpecRecord] = []

        for agent in agents:
            current = next(
                (item for item in agent.versions if item.version == agent.current_version),
                None,
            )

            if current is not None:
                records.append(self._to_record(agent, current))

        return records

    def update(
        self,
        spec_id: UUID,
        expected_version: int,
        spec: AgentSpecDefinition,
        change_summary: str,
    ) -> AgentSpecRecord | None:
        try:
            with self._session.begin():
                agent = self._session.scalar(
                    select(AgentSpecModel).where(AgentSpecModel.id == spec_id).with_for_update()
                )

                if agent is None:
                    return None

                if agent.current_version != expected_version:
                    raise VersionConflictError(
                        "Expected version "
                        f"{expected_version}, current version is "
                        f"{agent.current_version}."
                    )

                next_version = agent.current_version + 1

                agent.name = spec.name
                agent.current_version = next_version

                # Flush the identity update first, but keep it
                # inside the same database transaction.
                self._session.flush()

                new_version = AgentSpecVersionModel(
                    agent_spec_id=agent.id,
                    version=next_version,
                    spec=spec.model_dump(mode="json"),
                    change_summary=change_summary,
                )

                self._session.add(new_version)

                # If this fails, the transaction rolls back both
                # the identity update and the version insertion.
                self._session.flush()

            self._session.expire(agent, ["versions"])

        except IntegrityError as exc:
            if _is_duplicate_agent_spec_name(exc):
                raise DuplicateAgentSpecNameError(spec.name) from exc
            raise

        record = self.get_by_id(spec_id)
        assert record is not None
        return record

    def list_versions(
        self,
        spec_id: UUID,
    ) -> list[AgentSpecVersionSummary] | None:
        agent = self._session.get(AgentSpecModel, spec_id)

        if agent is None:
            return None

        statement = (
            select(AgentSpecVersionModel)
            .where(AgentSpecVersionModel.agent_spec_id == spec_id)
            .order_by(AgentSpecVersionModel.version.asc())
        )

        versions = self._session.scalars(statement).all()

        return [
            AgentSpecVersionSummary(
                version=item.version,
                change_summary=item.change_summary,
                created_at=item.created_at,
            )
            for item in versions
        ]

    def get_version(
        self,
        spec_id: UUID,
        version: int,
    ) -> AgentSpecVersionRecord | None:
        statement = select(AgentSpecVersionModel).where(
            AgentSpecVersionModel.agent_spec_id == spec_id,
            AgentSpecVersionModel.version == version,
        )

        item = self._session.scalar(statement)

        return self._to_version_record(item) if item is not None else None

    def rollback(
        self,
        spec_id: UUID,
        expected_version: int,
        target_version: int,
    ) -> AgentSpecRecord | None:
        target_name = "unknown"

        try:
            with self._session.begin():
                agent = self._session.scalar(
                    select(AgentSpecModel).where(AgentSpecModel.id == spec_id).with_for_update()
                )

                if agent is None:
                    return None

                if agent.current_version != expected_version:
                    raise VersionConflictError(
                        "Expected version "
                        f"{expected_version}, current version is "
                        f"{agent.current_version}."
                    )

                target = self._session.scalar(
                    select(AgentSpecVersionModel).where(
                        AgentSpecVersionModel.agent_spec_id == spec_id,
                        AgentSpecVersionModel.version == target_version,
                    )
                )

                if target is None:
                    return None

                target_name = target.spec["name"]

                new_version = agent.current_version + 1

                agent.current_version = new_version
                agent.name = target_name

                # Keep both writes in the same transaction.
                self._session.flush()

                rollback_version = AgentSpecVersionModel(
                    agent_spec_id=agent.id,
                    version=new_version,
                    spec=target.spec,
                    change_summary=f"Rollback to version {target_version}",
                )

                self._session.add(rollback_version)
                self._session.flush()

            self._session.expire(agent, ["versions"])

        except IntegrityError as exc:
            if _is_duplicate_agent_spec_name(exc):
                raise DuplicateAgentSpecNameError(target_name) from exc
            raise

        record = self.get_by_id(spec_id)
        assert record is not None
        return record
