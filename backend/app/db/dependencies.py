from collections.abc import Generator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from backend.app.db.session import build_engine, build_session_factory


def get_db_session(request: Request) -> Generator[Session, None, None]:
    """Provide one database session per request and always close it."""
    session_factory = request.app.state.session_factory
    if session_factory is None:
        # Initialize once on first DB use. Health endpoints can still answer
        # while PostgreSQL is starting or temporarily unavailable.
        with request.app.state.database_init_lock:
            session_factory = request.app.state.session_factory
            if session_factory is None:
                engine = build_engine(request.app.state.database_url)
                session_factory = build_session_factory(engine)
                request.app.state.engine = engine
                request.app.state.session_factory = session_factory

    with session_factory() as session:
        yield session


DatabaseSession = Annotated[Session, Depends(get_db_session)]
