from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.api.security import require_api_key
from backend.app.db.dependencies import DatabaseSession
from backend.app.repositories.agent_spec_repository import (
    DuplicateAgentSpecNameError,
    VersionConflictError,
)
from backend.app.schemas.agent_spec import (
    AgentSpecDefinition,
    AgentSpecRecord,
    AgentSpecRollbackRequest,
    AgentSpecUpdateRequest,
    AgentSpecVersionRecord,
    AgentSpecVersionSummary,
)
from backend.app.services.agent_spec_service import AgentSpecService

router = APIRouter(dependencies=[Depends(require_api_key)])


def get_agent_spec_service(session: DatabaseSession) -> AgentSpecService:
    return AgentSpecService(session)


AgentSpecServiceDependency = Annotated[AgentSpecService, Depends(get_agent_spec_service)]


@router.post(
    "",
    response_model=AgentSpecRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Create an AgentSpec and its initial version",
)
def create_agent_spec(
    payload: AgentSpecDefinition,
    service: AgentSpecServiceDependency,
) -> AgentSpecRecord:
    try:
        return service.create(payload)
    except DuplicateAgentSpecNameError as exc:
        raise HTTPException(
            status_code=409,
            detail="An AgentSpec with this name already exists.",
        ) from exc


@router.get("", response_model=list[AgentSpecRecord], summary="List AgentSpecs")
def list_agent_specs(service: AgentSpecServiceDependency) -> list[AgentSpecRecord]:
    return service.list_all()


@router.get(
    "/{spec_id}", response_model=AgentSpecRecord, summary="Get the current AgentSpec version"
)
def get_agent_spec(spec_id: UUID, service: AgentSpecServiceDependency) -> AgentSpecRecord:
    record = service.get(spec_id)
    if record is None:
        raise HTTPException(status_code=404, detail="AgentSpec was not found.")
    return record


@router.put("/{spec_id}", response_model=AgentSpecRecord, summary="Create a new AgentSpec version")
def update_agent_spec(
    spec_id: UUID,
    payload: AgentSpecUpdateRequest,
    service: AgentSpecServiceDependency,
) -> AgentSpecRecord:
    try:
        record = service.update(
            spec_id,
            payload.expected_version,
            payload.spec,
            payload.change_summary,
        )
    except VersionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DuplicateAgentSpecNameError as exc:
        raise HTTPException(
            status_code=409,
            detail="An AgentSpec with this name already exists.",
        ) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="AgentSpec was not found.")
    return record


@router.get(
    "/{spec_id}/versions",
    response_model=list[AgentSpecVersionSummary],
    summary="List AgentSpec version history",
)
def list_agent_spec_versions(
    spec_id: UUID,
    service: AgentSpecServiceDependency,
) -> list[AgentSpecVersionSummary]:
    versions = service.list_versions(spec_id)
    if versions is None:
        raise HTTPException(status_code=404, detail="AgentSpec was not found.")
    return versions


@router.get(
    "/{spec_id}/versions/{version}",
    response_model=AgentSpecVersionRecord,
    summary="Get a specific AgentSpec version",
)
def get_agent_spec_version(
    spec_id: UUID,
    version: int,
    service: AgentSpecServiceDependency,
) -> AgentSpecVersionRecord:
    record = service.get_version(spec_id, version)
    if record is None:
        raise HTTPException(status_code=404, detail="AgentSpec version was not found.")
    return record


@router.post(
    "/{spec_id}/rollback",
    response_model=AgentSpecRecord,
    summary="Create a new version by restoring an earlier snapshot",
)
def rollback_agent_spec(
    spec_id: UUID,
    payload: AgentSpecRollbackRequest,
    service: AgentSpecServiceDependency,
) -> AgentSpecRecord:
    try:
        record = service.rollback(
            spec_id,
            payload.expected_version,
            payload.target_version,
        )
    except VersionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except DuplicateAgentSpecNameError as exc:
        raise HTTPException(
            status_code=409,
            detail="The restored AgentSpec name is already in use.",
        ) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="AgentSpec or target version was not found.")
    return record
