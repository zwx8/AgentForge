from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from sqlalchemy.orm import Session, sessionmaker

from backend.app.agents.runtime import AgentRuntime
from backend.app.api.router import api_router
from backend.app.api.routes.agent_builds import (
    router as agent_builds_router,
)
from backend.app.api.routes.agent_builds_v2 import router as agent_builds_v2_router
from backend.app.api.routes.agent_execution import (
    router as agent_execution_router,
)
from backend.app.api.routes.agent_specs import router as agent_specs_router
from backend.app.api.routes.approvals import router as approvals_router
from backend.app.core.config import get_settings, get_target_model_config
from backend.app.db.session import build_engine, build_session_factory
from backend.app.llm.factory import create_llm_client
from backend.app.services.agent_build_service import (
    AgentBuildService,
)
from backend.app.services.agent_build_v2_service import AgentBuildV2Service
from backend.app.tools.audit_scheduler import AuditVerificationScheduler
from backend.app.tools.executor import ToolExecutor
from backend.app.tools.postgres_approval import PostgreSQLApprovalService
from backend.app.tools.registry import ToolRegistry


def create_app(
    session_factory: sessionmaker[Session] | None = None,
    api_key: str | None = None,
    approval_admin_api_key: str | None = None,
) -> FastAPI:
    """Application factory with optional injected database dependencies."""

    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        scheduler = None
        llm_client = None
        executor = None

        try:
            # Initialize the database session factory once.
            # Reuse an injected factory when provided.
            with app.state.database_init_lock:
                current_factory = app.state.session_factory

                if current_factory is None:
                    engine = build_engine(app.state.database_url)
                    current_factory = build_session_factory(engine)

                    app.state.engine = engine
                    app.state.session_factory = current_factory
                    app.state.owns_engine = True

            # Initialize persistent approval service.
            approval_service = PostgreSQLApprovalService(
                session_factory=current_factory,
                authorize_approver=lambda approver_id, tool_name: (
                    approver_id == app.state.approval_admin_id
                ),
            )

            app.state.approval_service = approval_service

            # Initialize the configured LLM client.
            llm_client = create_llm_client()
            app.state.llm_client = llm_client

            # Initialize the Agent development service.
            app.state.agent_build_service = AgentBuildService(
                llm_client=llm_client,
                target_model=get_target_model_config(),
            )

            # Initialize trusted tool registry.
            # Only explicitly implemented BaseTool instances
            # should be registered here.
            registry = ToolRegistry()
            app.state.tool_registry = registry

            # Initialize the shared executor.
            executor = ToolExecutor(
                registry,
                approval_service=approval_service,
            )
            app.state.tool_executor = executor

            # Initialize one application-scoped Agent Runtime.
            app.state.agent_runtime = AgentRuntime(
                llm_client=llm_client,
                registry=registry,
                executor=executor,
                approval_service=approval_service,
            )

            # Preserve the existing audit scheduler.
            if settings.audit_scheduler_enabled:
                scheduler = AuditVerificationScheduler(
                    session_factory=current_factory,
                    interval_seconds=(settings.audit_scheduler_interval_seconds),
                )

                app.state.audit_scheduler = scheduler
                scheduler.start()

            app.state.agent_build_v2_service = AgentBuildV2Service()
            yield

        finally:
            if app.state.agent_build_v2_service is not None:
                app.state.agent_build_v2_service.close()
                app.state.agent_build_v2_service = None
            # Stop background scheduler first.
            if scheduler is not None:
                scheduler.stop()
                app.state.audit_scheduler = None

            app.state.agent_build_service = None
            # Clear Runtime references before releasing dependencies.
            app.state.agent_runtime = None
            app.state.approval_service = None
            app.state.tool_registry = None
            app.state.tool_executor = None
            app.state.llm_client = None
            app.state.agent_build_service = None

            # Release executor resources.
            if executor is not None:
                executor.close()

            # Release LLM HTTP resources.
            if llm_client is not None:
                close = getattr(llm_client, "close", None)

                if callable(close):
                    close()

            # Dispose only engines owned by this application.
            if app.state.owns_engine and app.state.engine is not None:
                app.state.engine.dispose()
                app.state.engine = None
                app.state.session_factory = None
                app.state.owns_engine = False

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=("Design, version, execute, and manage AI Agent specifications."),
        lifespan=lifespan,
    )

    configured_api_key = api_key
    configured_admin_key = approval_admin_api_key

    if configured_admin_key is None:
        if settings.approval_admin_api_key is not None:
            configured_admin_key = settings.approval_admin_api_key.get_secret_value()

    app.state.approval_admin_api_key = configured_admin_key
    app.state.approval_admin_id = settings.approval_admin_id

    if configured_api_key is None and settings.api_key is not None:
        configured_api_key = settings.api_key.get_secret_value()

    app.state.api_key = configured_api_key
    app.state.database_url = settings.database_url

    app.state.engine = None
    app.state.session_factory = session_factory
    app.state.database_init_lock = Lock()
    app.state.owns_engine = False

    app.state.audit_scheduler = None
    app.state.agent_build_v2_service = None

    app.state.agent_runtime = None
    app.state.approval_service = None
    app.state.tool_registry = None
    app.state.tool_executor = None
    app.state.llm_client = None

    # Existing API routers.
    app.include_router(api_router)

    app.include_router(
        agent_specs_router,
        prefix=f"{settings.api_v1_prefix}/agent-specs",
        tags=["agent-specs"],
    )

    app.include_router(
        approvals_router,
        prefix=f"{settings.api_v1_prefix}/approvals",
        tags=["approvals"],
    )

    # New Agent Execution API.
    app.include_router(
        agent_execution_router,
        prefix=f"{settings.api_v1_prefix}/agent-executions",
        tags=["agent-executions"],
    )

    # Agent development and project delivery API.
    app.include_router(
        agent_builds_router,
        prefix=f"{settings.api_v1_prefix}/agent-builds",
        tags=["agent-builds"],
    )

    app.include_router(
        agent_builds_v2_router,
        prefix=f"{settings.api_v1_prefix}/agent-builds/v2",
        tags=["agent-builds-v2"],
    )

    return app


app = create_app()
