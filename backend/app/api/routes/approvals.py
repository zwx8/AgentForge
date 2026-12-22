from datetime import datetime
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from pydantic import BaseModel, ConfigDict, Field

from backend.app.api.security import (
    require_api_key,
    require_approval_admin,
)
from backend.app.db.dependencies import DatabaseSession
from backend.app.tools.approval import (
    ApprovalNotFoundError,
    ApprovalPermissionError,
    ApprovalStateError,
)
from backend.app.tools.audit_alert_service import AuditAlertService
from backend.app.tools.audit_verification_service import (
    AuditVerificationRun,
    AuditVerificationService,
)
from backend.app.tools.audit_verifier import ApprovalAuditVerifier
from backend.app.tools.postgres_approval import (
    PostgreSQLApprovalService,
)

router = APIRouter()


class ApprovalCreateRequest(BaseModel):
    """Request body for creating a tool approval request."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(
        min_length=2,
        max_length=64,
    )

    arguments: dict[str, Any]

    ttl_seconds: int | None = Field(
        default=None,
        ge=1,
    )


class ApprovalResponse(BaseModel):
    """Public approval request information."""

    id: str
    tool_name: str
    requester_id: str
    status: str
    created_at: str
    expires_at: str


class ApprovalListResponse(BaseModel):
    """Paginated approval request response."""

    items: list[ApprovalResponse]
    total: int
    offset: int
    limit: int


class ApprovalTokenResponse(BaseModel):
    """Response containing a one-time approval token."""

    request_id: str
    status: str
    approval_token: str


class ApprovalAuditLogResponse(BaseModel):
    """Public approval audit log information."""

    id: str
    request_id: str
    event_type: str
    actor_id: str
    tool_name: str
    outcome: str
    details: dict[str, Any]
    created_at: str


class ApprovalAuditLogListResponse(BaseModel):
    """Paginated approval audit log response."""

    items: list[ApprovalAuditLogResponse]
    total: int
    offset: int
    limit: int


class ApprovalAuditVerificationResponse(BaseModel):
    """Response containing audit chain verification results."""

    valid: bool
    checked_records: int
    last_sequence: int
    last_hash: str
    error_code: str | None = None
    error_message: str | None = None


class AuditVerificationRunResponse(BaseModel):
    """Response for a newly executed audit verification."""

    history_id: str
    valid: bool
    checked_records: int
    last_sequence: int
    last_hash: str
    error_code: str | None = None
    error_message: str | None = None
    started_at: datetime
    completed_at: datetime
    duration_ms: int


class AuditVerificationHistoryResponse(BaseModel):
    """Persisted audit verification history."""

    id: str
    status: str
    checked_records: int
    last_sequence: int
    last_hash: str
    error_code: str | None = None
    error_message: str | None = None
    triggered_by: str
    started_at: datetime
    completed_at: datetime
    duration_ms: int
    created_at: datetime


class AuditVerificationHistoryListResponse(BaseModel):
    """Paginated audit verification history."""

    items: list[AuditVerificationHistoryResponse]
    total: int
    offset: int
    limit: int


class AuditAlertResponse(BaseModel):
    """Public audit alert information."""

    id: str
    fingerprint: str
    status: str
    severity: str
    error_code: str
    message: str
    occurrence_count: int
    first_verification_id: str | None = None
    last_verification_id: str | None = None
    first_seen_at: datetime
    last_seen_at: datetime
    acknowledged_by: str | None = None
    acknowledged_at: datetime | None = None
    resolved_by: str | None = None
    resolved_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class AuditAlertListResponse(BaseModel):
    """Paginated audit alert response."""

    items: list[AuditAlertResponse]
    total: int
    offset: int
    limit: int


def get_approval_service(
    request: Request,
    _session: DatabaseSession,
) -> PostgreSQLApprovalService:
    """Build the persistent approval service."""

    session_factory = request.app.state.session_factory

    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database session factory is unavailable.",
        )

    admin_id = request.app.state.approval_admin_id

    if not admin_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Approval administrator is not configured.",
        )

    return PostgreSQLApprovalService(
        session_factory=session_factory,
        authorize_approver=lambda approver_id, tool_name: approver_id == admin_id,
    )


ApprovalServiceDependency = Annotated[
    PostgreSQLApprovalService,
    Depends(get_approval_service),
]


def get_audit_verification_service(
    request: Request,
    _session: DatabaseSession,
) -> AuditVerificationService:
    """Build the audit verification service."""

    session_factory = request.app.state.session_factory

    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database session factory is unavailable.",
        )

    return AuditVerificationService(
        session_factory=session_factory,
    )


AuditVerificationServiceDependency = Annotated[
    AuditVerificationService,
    Depends(get_audit_verification_service),
]

AgentAuthentication = Annotated[
    None,
    Depends(require_api_key),
]

AdminIdentity = Annotated[
    str,
    Depends(require_approval_admin),
]


def get_audit_alert_service(
    request: Request,
    _session: DatabaseSession,
) -> AuditAlertService:
    """Build the audit alert service."""

    session_factory = request.app.state.session_factory

    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database session factory is unavailable.",
        )

    return AuditAlertService(
        session_factory=session_factory,
    )


AuditAlertServiceDependency = Annotated[
    AuditAlertService,
    Depends(get_audit_alert_service),
]


def serialize_request(record: Any) -> ApprovalResponse:
    """Convert an approval request into its API representation."""

    return ApprovalResponse(
        id=record.id,
        tool_name=record.tool_name,
        requester_id=record.requester_id,
        status=record.status,
        created_at=record.created_at.isoformat(),
        expires_at=record.expires_at.isoformat(),
    )


def serialize_audit_verification(
    record: Any,
) -> AuditVerificationHistoryResponse:
    """Convert an audit verification record into its API representation."""

    return AuditVerificationHistoryResponse(
        id=record.id,
        status=record.status,
        checked_records=record.checked_records,
        last_sequence=record.last_sequence,
        last_hash=record.last_hash,
        error_code=record.error_code,
        error_message=record.error_message,
        triggered_by=record.triggered_by,
        started_at=record.started_at,
        completed_at=record.completed_at,
        duration_ms=record.duration_ms,
        created_at=record.created_at,
    )


def serialize_audit_alert(record: Any) -> AuditAlertResponse:
    """Convert an audit alert into its API representation."""

    return AuditAlertResponse(
        id=record.id,
        fingerprint=record.fingerprint,
        status=record.status,
        severity=record.severity,
        error_code=record.error_code,
        message=record.message,
        occurrence_count=record.occurrence_count,
        first_verification_id=record.first_verification_id,
        last_verification_id=record.last_verification_id,
        first_seen_at=record.first_seen_at,
        last_seen_at=record.last_seen_at,
        acknowledged_by=record.acknowledged_by,
        acknowledged_at=record.acknowledged_at,
        resolved_by=record.resolved_by,
        resolved_at=record.resolved_at,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.post(
    "",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a tool approval request",
)
def create_approval(
    payload: ApprovalCreateRequest,
    _agent_key: AgentAuthentication,
    service: ApprovalServiceDependency,
) -> ApprovalResponse:
    """Allow an authenticated Agent service to request approval."""

    try:
        record = service.create_request(
            tool_name=payload.tool_name,
            arguments=payload.arguments,
            requester_id="agent-service",
            ttl_seconds=payload.ttl_seconds,
        )

        return serialize_request(record)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "",
    response_model=ApprovalListResponse,
    summary="List approval requests",
)
def list_approvals(
    _admin_id: AdminIdentity,
    service: ApprovalServiceDependency,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    approval_status: Annotated[
        str | None,
        Query(
            alias="status",
            pattern="^(pending|approved|rejected|consumed|expired)$",
        ),
    ] = None,
    tool_name: Annotated[
        str | None,
        Query(min_length=2, max_length=64),
    ] = None,
    requester_id: Annotated[
        str | None,
        Query(min_length=1, max_length=128),
    ] = None,
) -> ApprovalListResponse:
    """Allow administrators to list and filter approval requests."""

    try:
        records, total = service.list_requests(
            offset=offset,
            limit=limit,
            status=approval_status,
            tool_name=tool_name,
            requester_id=requester_id,
        )

        return ApprovalListResponse(
            items=[serialize_request(record) for record in records],
            total=total,
            offset=offset,
            limit=limit,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/audit-logs",
    response_model=ApprovalAuditLogListResponse,
    summary="List approval audit logs",
)
def list_approval_audit_logs(
    _admin_id: AdminIdentity,
    service: ApprovalServiceDependency,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    request_id: Annotated[
        str | None,
        Query(min_length=1, max_length=64),
    ] = None,
    event_type: Annotated[
        str | None,
        Query(min_length=1, max_length=64),
    ] = None,
    actor_id: Annotated[
        str | None,
        Query(min_length=1, max_length=128),
    ] = None,
) -> ApprovalAuditLogListResponse:
    """Allow administrators to query approval audit logs."""

    try:
        records, total = service.list_audit_logs(
            offset=offset,
            limit=limit,
            request_id=request_id,
            event_type=event_type,
            actor_id=actor_id,
        )

        return ApprovalAuditLogListResponse(
            items=[
                ApprovalAuditLogResponse(
                    id=record["id"],
                    request_id=record["request_id"],
                    event_type=record["event_type"],
                    actor_id=record["actor_id"],
                    tool_name=record["tool_name"],
                    outcome=record["outcome"],
                    details=record["details"],
                    created_at=record["created_at"].isoformat(),
                )
                for record in records
            ],
            total=total,
            offset=offset,
            limit=limit,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/audit/verify",
    response_model=ApprovalAuditVerificationResponse,
    summary="Verify approval audit hash chain",
)
def verify_approval_audit(
    _admin_id: AdminIdentity,
    request: Request,
    _session: DatabaseSession,
) -> ApprovalAuditVerificationResponse:
    """Allow administrators to verify the complete audit hash chain."""

    session_factory = request.app.state.session_factory

    if session_factory is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database session factory is unavailable.",
        )

    result = ApprovalAuditVerifier(session_factory).verify()

    return ApprovalAuditVerificationResponse(
        valid=result.valid,
        checked_records=result.checked_records,
        last_sequence=result.last_sequence,
        last_hash=result.last_hash,
        error_code=result.error_code,
        error_message=result.error_message,
    )


@router.post(
    "/audit/verify",
    response_model=AuditVerificationRunResponse,
    summary="Run and persist approval audit verification",
)
def run_approval_audit_verification(
    admin_id: AdminIdentity,
    service: AuditVerificationServiceDependency,
) -> AuditVerificationRunResponse:
    """Run audit verification and persist the result."""

    try:
        run: AuditVerificationRun = service.run(
            triggered_by=admin_id,
        )

        return AuditVerificationRunResponse(
            history_id=run.history_id,
            valid=run.result.valid,
            checked_records=run.result.checked_records,
            last_sequence=run.result.last_sequence,
            last_hash=run.result.last_hash,
            error_code=run.result.error_code,
            error_message=run.result.error_message,
            started_at=run.started_at,
            completed_at=run.completed_at,
            duration_ms=run.duration_ms,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/audit/verifications",
    response_model=AuditVerificationHistoryListResponse,
    summary="List audit verification history",
)
def list_audit_verifications(
    _admin_id: AdminIdentity,
    service: AuditVerificationServiceDependency,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    verification_status: Annotated[
        str | None,
        Query(
            alias="status",
            pattern="^(valid|invalid)$",
        ),
    ] = None,
    triggered_by: Annotated[
        str | None,
        Query(min_length=1, max_length=128),
    ] = None,
) -> AuditVerificationHistoryListResponse:
    """List and filter audit verification history."""

    try:
        records, total = service.list_history(
            offset=offset,
            limit=limit,
            status=verification_status,
            triggered_by=triggered_by,
        )

        return AuditVerificationHistoryListResponse(
            items=[serialize_audit_verification(record) for record in records],
            total=total,
            offset=offset,
            limit=limit,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/audit/verifications/{verification_id}",
    response_model=AuditVerificationHistoryResponse,
    summary="Get audit verification history",
)
def get_audit_verification(
    verification_id: str,
    _admin_id: AdminIdentity,
    service: AuditVerificationServiceDependency,
) -> AuditVerificationHistoryResponse:
    """Retrieve one audit verification history record."""

    record = service.get_history(verification_id)

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audit verification history not found.",
        )

    return serialize_audit_verification(record)


@router.get(
    "/audit/alerts",
    response_model=AuditAlertListResponse,
    summary="List audit alerts",
)
def list_audit_alerts(
    _admin_id: AdminIdentity,
    service: AuditAlertServiceDependency,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    alert_status: Annotated[
        str | None,
        Query(
            alias="status",
            pattern="^(open|acknowledged|resolved)$",
        ),
    ] = None,
    severity: Annotated[
        str | None,
        Query(pattern="^(warning|critical)$"),
    ] = None,
) -> AuditAlertListResponse:
    """List and filter audit alerts."""

    try:
        records, total = service.list_alerts(
            offset=offset,
            limit=limit,
            status=alert_status,
            severity=severity,
        )

        return AuditAlertListResponse(
            items=[serialize_audit_alert(record) for record in records],
            total=total,
            offset=offset,
            limit=limit,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/audit/alerts/{alert_id}",
    response_model=AuditAlertResponse,
    summary="Get audit alert details",
)
def get_audit_alert(
    alert_id: str,
    _admin_id: AdminIdentity,
    service: AuditAlertServiceDependency,
) -> AuditAlertResponse:
    """Retrieve one audit alert."""

    record = service.get_alert(alert_id)

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Audit alert not found.",
        )

    return serialize_audit_alert(record)


@router.post(
    "/audit/alerts/{alert_id}/acknowledge",
    response_model=AuditAlertResponse,
    summary="Acknowledge an audit alert",
)
def acknowledge_audit_alert(
    alert_id: str,
    admin_id: AdminIdentity,
    service: AuditAlertServiceDependency,
) -> AuditAlertResponse:
    """Allow an administrator to acknowledge an audit alert."""

    try:
        record = service.acknowledge(
            alert_id,
            acknowledged_by=admin_id,
        )

        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Audit alert not found.",
            )

        return serialize_audit_alert(record)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post(
    "/audit/alerts/{alert_id}/resolve",
    response_model=AuditAlertResponse,
    summary="Resolve an audit alert",
)
def resolve_audit_alert(
    alert_id: str,
    admin_id: AdminIdentity,
    service: AuditAlertServiceDependency,
) -> AuditAlertResponse:
    """Allow an administrator to resolve an audit alert."""

    try:
        record = service.resolve(
            alert_id,
            resolved_by=admin_id,
        )

        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Audit alert not found.",
            )

        return serialize_audit_alert(record)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.get(
    "/{request_id}",
    response_model=ApprovalResponse,
    summary="Get approval request",
)
def get_approval(
    request_id: str,
    _admin_id: AdminIdentity,
    service: ApprovalServiceDependency,
) -> ApprovalResponse:
    """Only an authenticated administrator can inspect requests."""

    try:
        record = service.get_request(request_id)
        return serialize_request(record)

    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval request not found.",
        ) from exc


@router.post(
    "/{request_id}/approve",
    response_model=ApprovalTokenResponse,
    summary="Approve a tool execution request",
)
def approve_request(
    request_id: str,
    approver_id: AdminIdentity,
    service: ApprovalServiceDependency,
) -> ApprovalTokenResponse:
    """Allow an authenticated administrator to approve a request."""

    try:
        token = service.approve(
            request_id,
            approver_id=approver_id,
        )

        return ApprovalTokenResponse(
            request_id=request_id,
            status="approved",
            approval_token=token,
        )

    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval request not found.",
        ) from exc

    except ApprovalPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approval permission denied.",
        ) from exc

    except ApprovalStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post(
    "/{request_id}/reject",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Reject a tool execution request",
)
def reject_request(
    request_id: str,
    approver_id: AdminIdentity,
    service: ApprovalServiceDependency,
) -> None:
    """Allow an authenticated administrator to reject a request."""

    try:
        service.reject(
            request_id,
            approver_id=approver_id,
        )

    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval request not found.",
        ) from exc

    except ApprovalPermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Approval permission denied.",
        ) from exc

    except ApprovalStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
