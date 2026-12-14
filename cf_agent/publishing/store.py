"""SQLAlchemy persistence for scheduled social posts (supports SQLite and Postgres)."""
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, create_engine, inspect, select, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class ScheduledPostRow(Base):
    __tablename__ = "scheduled_posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), nullable=False)
    post_copy: Mapped[str] = mapped_column(Text, nullable=False)
    banner_path: Mapped[str] = mapped_column(Text, nullable=False)
    scheduled_timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    api_payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    headline: Mapped[str | None] = mapped_column(String(120), nullable=True)
    cta: Mapped[str | None] = mapped_column(String(60), nullable=True)
    publish_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="sandbox")
    external_post_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "platform": self.platform,
            "post_copy": self.post_copy,
            "banner_path": self.banner_path,
            "headline": self.headline,
            "cta": self.cta,
            "scheduled_timestamp": self.scheduled_timestamp,
            "api_payload_json": self.api_payload_json,
            "status": self.status,
            "publish_mode": self.publish_mode,
            "external_post_id": self.external_post_id,
            "attempts": self.attempts,
            "last_error": self.last_error,
            "created_at": self.created_at,
            "published_at": self.published_at.isoformat() if self.published_at else None,
        }


_MIGRATION_COLUMNS = {
    "headline": "VARCHAR(120)",
    "cta": "VARCHAR(60)",
    "publish_mode": "VARCHAR(32) NOT NULL DEFAULT 'sandbox'",
    "external_post_id": "VARCHAR(128)",
    "attempts": "INTEGER NOT NULL DEFAULT 0",
    "last_error": "TEXT",
    "published_at": "DATETIME",
}


def _parse_iso_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class PostStore:
    """Thread-safe SQLAlchemy repository for queued, published, and failed social posts."""

    def __init__(self, database_url: str) -> None:
        if database_url.startswith("sqlite:///"):
            raw_path = database_url.removeprefix("sqlite:///")
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, future=True, connect_args=connect_args)
        Base.metadata.create_all(self.engine)
        self._ensure_columns()
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def _ensure_columns(self) -> None:
        """Upgrade older Pillar 2 SQLite tables transparently without losing queued rows."""
        insp = inspect(self.engine)
        if not insp.has_table("scheduled_posts"):
            return
        existing = {col["name"] for col in insp.get_columns("scheduled_posts")}
        missing = [
            (name, ddl) for name, ddl in _MIGRATION_COLUMNS.items() if name not in existing
        ]
        if not missing:
            return
        with self.engine.begin() as conn:
            for name, ddl in missing:
                conn.execute(text(f"ALTER TABLE scheduled_posts ADD COLUMN {name} {ddl}"))

    def enqueue(
        self,
        *,
        platform: str,
        post_copy: str,
        banner_path: str,
        scheduled_timestamp: str,
        api_payload_json: str,
        headline: str | None = None,
        cta: str | None = None,
        publish_mode: str = "sandbox",
    ) -> dict[str, Any]:
        row = ScheduledPostRow(
            platform=platform,
            post_copy=post_copy,
            banner_path=banner_path,
            headline=headline,
            cta=cta,
            scheduled_timestamp=scheduled_timestamp,
            api_payload_json=api_payload_json,
            status="queued",
            publish_mode=publish_mode,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def get_post(self, post_id: int) -> dict[str, Any] | None:
        with self._session_factory() as session:
            row = session.get(ScheduledPostRow, post_id)
            return row.to_dict() if row is not None else None

    def list_posts(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._session_factory() as session:
            stmt = select(ScheduledPostRow).order_by(ScheduledPostRow.id.asc())
            if status is not None:
                stmt = stmt.where(ScheduledPostRow.status == status)
            return [row.to_dict() for row in session.scalars(stmt).all()]

    def due_posts(self, now: datetime | None = None) -> list[dict[str, Any]]:
        cutoff = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        queued = self.list_posts(status="queued")
        due: list[dict[str, Any]] = []
        for item in queued:
            if _parse_iso_utc(item["scheduled_timestamp"]) <= cutoff:
                due.append(item)
        return due

    def mark_published(
        self, post_id: int, *, external_post_id: str, publish_mode: str
    ) -> dict[str, Any]:
        with self._session_factory() as session:
            row = session.get(ScheduledPostRow, post_id)
            if row is None:
                raise KeyError(f"Unknown scheduled post id: {post_id}")
            row.status = "published"
            row.publish_mode = publish_mode
            row.external_post_id = external_post_id
            row.attempts += 1
            row.last_error = None
            row.published_at = datetime.now(timezone.utc)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def mark_failed(self, post_id: int, *, error: str) -> dict[str, Any]:
        with self._session_factory() as session:
            row = session.get(ScheduledPostRow, post_id)
            if row is None:
                raise KeyError(f"Unknown scheduled post id: {post_id}")
            row.status = "failed"
            row.attempts += 1
            row.last_error = error[:1000]
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def dispose(self) -> None:
        self.engine.dispose()
