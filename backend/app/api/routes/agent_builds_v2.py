from fastapi import APIRouter, Depends, HTTPException, Request, Response

from backend.app.api.security import require_api_key
from backend.app.schemas.agent_build import AgentBuildRequest
from backend.app.services.agent_build_v2_service import BuildCapacityError

router = APIRouter(dependencies=[Depends(require_api_key)])


def service(request: Request):
    value = getattr(request.app.state, "agent_build_v2_service", None)
    if value is None:
        raise HTTPException(503, "Build service unavailable.")
    return value


@router.post("", status_code=202)
def submit(payload: AgentBuildRequest, request: Request):
    try:
        return service(request).submit(payload.request)
    except BuildCapacityError as exc:
        raise HTTPException(429, str(exc)) from None


@router.get("")
def list_builds(request: Request, limit: int = 50):
    try:
        return service(request).list_builds(limit=limit)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


@router.get("/{build_id}")
def status(build_id: str, request: Request):
    try:
        return service(request).status(build_id)
    except KeyError:
        raise HTTPException(404, "Build not found.") from None


@router.get("/{build_id}/report")
def report(build_id: str, request: Request):
    try:
        return service(request).report(build_id)
    except KeyError:
        raise HTTPException(404, "Build not found.") from None


@router.get("/{build_id}/download")
def download(build_id: str, request: Request):
    try:
        archive = service(request).download(build_id)
    except KeyError:
        raise HTTPException(404, "Build not found.") from None
    if archive is None:
        raise HTTPException(409, "Build has not passed verification.")
    return Response(
        archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="agent-project.zip"',
            "Cache-Control": "no-store",
        },
    )


@router.post("/{build_id}/resume", status_code=202)
def resume(build_id: str, request: Request):
    try:
        return service(request).resume(build_id)
    except KeyError:
        raise HTTPException(404, "Checkpoint not found.") from None
    except BuildCapacityError as exc:
        raise HTTPException(429, str(exc)) from None
    except (ValueError, TypeError, OSError):
        raise HTTPException(409, "Checkpoint unavailable or invalid.") from None
