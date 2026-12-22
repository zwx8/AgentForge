import logging
from threading import Event, Lock, Thread

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.tools.audit_alert_service import AuditAlertService
from backend.app.tools.audit_verification_service import (
    AuditVerificationService,
)

logger = logging.getLogger(__name__)

# Stable application-wide PostgreSQL advisory lock key.
AUDIT_SCHEDULER_LOCK_KEY = 731942061


class AuditVerificationScheduler:
    """Run periodic audit verification with cross-process PostgreSQL locking."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        interval_seconds: int = 300,
    ) -> None:
        if interval_seconds < 1:
            raise ValueError("interval_seconds must be at least 1.")

        self._session_factory = session_factory
        self._interval_seconds = interval_seconds
        self._service = AuditVerificationService(
            session_factory=session_factory,
        )
        self._alert_service = AuditAlertService(
            session_factory=session_factory,
        )
        self._stop_event = Event()
        self._local_lock = Lock()
        self._thread: Thread | None = None

    def start(self) -> None:
        """Start the scheduler once."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = Thread(
            target=self._run_loop,
            name="agentforge-audit-scheduler",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Audit scheduler started; interval=%s seconds.",
            self._interval_seconds,
        )

    def stop(self, timeout: float = 10.0) -> None:
        """Request shutdown and wait for the worker thread."""
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=timeout)

            if self._thread.is_alive():
                logger.warning("Audit scheduler did not stop within timeout.")

    def run_once(self) -> bool:
        """Execute one verification, skipping concurrent executions."""
        if not self._local_lock.acquire(blocking=False):
            logger.info("Audit verification is already running in this process.")
            return False

        try:
            session = self._session_factory()
            try:
                engine = session.get_bind()
            finally:
                session.close()

            if not isinstance(engine, Engine):
                raise RuntimeError("Audit scheduler requires an SQLAlchemy Engine.")

            if engine.dialect.name == "postgresql":
                return self._run_with_postgres_lock(engine)

            # SQLite and other development databases only receive
            # process-local concurrency protection.
            return self._execute_verification()

        finally:
            self._local_lock.release()

    def _run_with_postgres_lock(self, engine: Engine) -> bool:
        """Hold a PostgreSQL advisory lock for the entire verification."""
        with engine.connect() as connection:
            acquired = connection.execute(
                text("SELECT pg_try_advisory_lock(:lock_key)"),
                {"lock_key": AUDIT_SCHEDULER_LOCK_KEY},
            ).scalar_one()

            if not acquired:
                logger.info("Audit verification skipped: another instance owns the lock.")
                return False

            try:
                return self._execute_verification()
            finally:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key)"),
                    {"lock_key": AUDIT_SCHEDULER_LOCK_KEY},
                )

    def _execute_verification(self) -> bool:
        """Run verification, persist history, and process audit alerts."""
        run = self._service.run(triggered_by="scheduled")

        logger.info(
            "Scheduled audit verification completed: "
            "history_id=%s valid=%s checked_records=%s duration_ms=%s",
            run.history_id,
            run.result.valid,
            run.result.checked_records,
            run.duration_ms,
        )

        alert = self._alert_service.process_verification(run)

        if alert is not None:
            logger.error(
                "AUDIT INTEGRITY ALERT: "
                "alert_id=%s severity=%s status=%s "
                "occurrence_count=%s error_code=%s",
                alert.id,
                alert.severity,
                alert.status,
                alert.occurrence_count,
                alert.error_code,
            )

        return True

    def _run_loop(self) -> None:
        """Run periodic verification until shutdown is requested."""
        while not self._stop_event.wait(self._interval_seconds):
            try:
                self.run_once()
            except Exception:
                logger.exception("Scheduled audit verification failed unexpectedly.")
