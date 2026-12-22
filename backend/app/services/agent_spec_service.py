from uuid import UUID

from sqlalchemy.orm import Session

from backend.app.repositories.agent_spec_repository import SQLAlchemyAgentSpecRepository
from backend.app.schemas.agent_spec import (
    AgentSpecDefinition,
    AgentSpecRecord,
    AgentSpecVersionRecord,
    AgentSpecVersionSummary,
)


class AgentSpecService:
    """Business-facing operations for AgentSpec lifecycle and version history."""

    def __init__(self, session: Session) -> None:
        self._repository = SQLAlchemyAgentSpecRepository(session)

    def create(self, spec: AgentSpecDefinition) -> AgentSpecRecord:
        return self._repository.create(spec)

    def get(self, spec_id: UUID) -> AgentSpecRecord | None:
        return self._repository.get_by_id(spec_id)

    def list_all(self) -> list[AgentSpecRecord]:
        return self._repository.list_all()

    def update(
        self, spec_id: UUID, expected_version: int, spec: AgentSpecDefinition, change_summary: str
    ) -> AgentSpecRecord | None:
        return self._repository.update(spec_id, expected_version, spec, change_summary)

    def list_versions(self, spec_id: UUID) -> list[AgentSpecVersionSummary] | None:
        return self._repository.list_versions(spec_id)

    def get_version(self, spec_id: UUID, version: int) -> AgentSpecVersionRecord | None:
        return self._repository.get_version(spec_id, version)

    def rollback(
        self, spec_id: UUID, expected_version: int, target_version: int
    ) -> AgentSpecRecord | None:
        return self._repository.rollback(spec_id, expected_version, target_version)
