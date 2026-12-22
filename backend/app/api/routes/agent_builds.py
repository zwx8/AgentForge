from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from backend.app.api.security import require_api_key
from backend.app.schemas.agent_build import (
    AgentBuildErrorResponse,
    AgentBuildRequest,
)
from backend.app.services.agent_build_service import (
    AgentBuildError,
    AgentBuildService,
)

router = APIRouter(
    dependencies=[Depends(require_api_key)],
)


def get_agent_build_service(
    request: Request,
) -> AgentBuildService:
    """Return the application-scoped Agent development service."""

    service = getattr(
        request.app.state,
        "agent_build_service",
        None,
    )

    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Agent build service is not initialized.",
        )

    return service


@router.post(
    "",
    response_class=Response,
    responses={
        200: {
            "description": "Generated Agent project ZIP archive.",
            "content": {
                "application/zip": {
                    "schema": {
                        "type": "string",
                        "format": "binary",
                    }
                }
            },
        },
        422: {
            "description": "Agent build failed.",
        },
        503: {
            "model": AgentBuildErrorResponse,
            "description": "Agent build service unavailable.",
        },
    },
)
def build_agent(
    payload: AgentBuildRequest,
    service: Annotated[
        AgentBuildService,
        Depends(get_agent_build_service),
    ],
) -> Response:
    """Develop and deliver a new Agent project."""

    try:
        result = service.build(payload.request)
    except AgentBuildError:
        raise HTTPException(
            status_code=422,
            detail="Agent project could not be built.",
        ) from None

    return Response(
        content=result.zip_content,
        media_type="application/zip",
        headers={
            "Content-Disposition": (f'attachment; filename="{result.filename}"'),
            "X-Agent-File-Count": str(result.file_count),
            "Cache-Control": "no-store",
        },
    )
