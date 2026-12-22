from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.app.api.security import require_api_key
from backend.app.db.dependencies import DatabaseSession
from backend.app.schemas.agent_execution import (
    AgentExecutionRequest,
    AgentExecutionResponse,
    AgentExecutionResumeRequest,
)
from backend.app.services.agent_execution_service import (
    AgentExecutionService,
    AgentSpecNotFoundError,
)
from backend.app.services.agent_spec_service import AgentSpecService

router = APIRouter(
    dependencies=[Depends(require_api_key)],
)


def get_execution_service(
    request: Request,
    session: DatabaseSession,
) -> AgentExecutionService:
    """Build a request-scoped service using the shared Runtime."""

    runtime = getattr(request.app.state, "agent_runtime", None)

    if runtime is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent Runtime is not initialized.",
        )

    return AgentExecutionService(
        agent_spec_service=AgentSpecService(session),
        runtime=runtime,
    )


AgentExecutionServiceDependency = Annotated[
    AgentExecutionService,
    Depends(get_execution_service),
]


def build_execution_response(
    result: Any,
) -> AgentExecutionResponse:
    return AgentExecutionResponse(
        status=result.status,
        content=result.content,
        execution_id=result.execution_id,
        steps=result.steps,
        tool_calls=result.tool_calls,
        approval_request_id=result.approval_request_id,
        error=result.error,
    )


@router.post(
    "",
    response_model=AgentExecutionResponse,
)
def execute_agent(
    payload: AgentExecutionRequest,
    service: AgentExecutionServiceDependency,
) -> AgentExecutionResponse:
    """Start an Agent execution."""

    try:
        result = service.execute(
            spec_id=payload.spec_id,
            user_input=payload.user_input,
        )

        return build_execution_response(result)

    except AgentSpecNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/resume",
    response_model=AgentExecutionResponse,
)
def resume_agent(
    payload: AgentExecutionResumeRequest,
    service: AgentExecutionServiceDependency,
) -> AgentExecutionResponse:
    """Resume an Agent execution after approval."""

    result = service.resume(
        execution_id=payload.execution_id,
        approval_token=payload.approval_token,
    )

    return build_execution_response(result)
