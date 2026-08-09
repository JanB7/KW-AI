"""PostgreSQL engine and schema helpers."""

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from .models import Base


def create_session_factory(database_url: str) -> sessionmaker[Session]:
    """Create production sessions only for an explicit PostgreSQL URL."""
    if make_url(database_url).get_backend_name() != "postgresql":
        raise ValueError("a PostgreSQL DATABASE_URL is required")
    return sessionmaker(create_engine(database_url), expire_on_commit=False)


def initialize_schema(engine: Engine) -> None:
    """Create required metadata tables when they are absent."""
    Base.metadata.create_all(engine)
