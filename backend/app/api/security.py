from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-AgentForge-API-Key", auto_error=False)


def require_api_key(
    request: Request,
    supplied_key: Annotated[str | None, Depends(api_key_header)],
) -> None:
    """Protect AgentSpec APIs with a shared development/service API key.

    This is a lightweight single-service guard, not multi-user authentication.
    Production deployments should replace it with OIDC/JWT and tenant-aware RBAC.
    """
    expected_key: str | None = request.app.state.api_key
    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured on this server.",
        )
    if supplied_key is None or not compare_digest(supplied_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
        )


admin_api_key_header = APIKeyHeader(
    name="X-AgentForge-Admin-Key",
    auto_error=False,
)


def require_approval_admin(
    request: Request,
    supplied_key: Annotated[
        str | None,
        Depends(admin_api_key_header),
    ],
) -> str:
    """Authenticate the configured approval administrator."""

    expected_key = request.app.state.approval_admin_api_key

    if not expected_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Approval administrator authentication is not configured.",
        )

    if supplied_key is None or not compare_digest(
        supplied_key,
        expected_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid administrator API key.",
        )

    return request.app.state.approval_admin_id
