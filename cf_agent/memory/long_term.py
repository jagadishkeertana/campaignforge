"""Long-term persistent Brand Memory: Always-On Policy Rules + Episodic Campaign Learnings."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi
from sqlalchemy import Integer, String, Text, UniqueConstraint, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_TOKEN_RE = re.compile(r"#?[a-z0-9]+")

DEFAULT_BRAND_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("visual", "brand_name", "CampaignForge", "Brand_Style_Guide.pdf, Page 1"),
    ("visual", "primary_hex", "#0F172A", "Brand_Style_Guide.pdf, Page 1"),
    ("visual", "accent_hex", "#3B82F6", "Brand_Style_Guide.pdf, Page 1"),
    (
        "platform_rule",
        "linkedin_emojis",
        "Never use emojis on LinkedIn posts or headlines",
        "Brand_Style_Guide.pdf, Page 2",
    ),
    (
        "platform_rule",
        "youtube_hook",
        "YouTube videos must open with a 5-second hook",
        "Brand_Style_Guide.pdf, Page 2",
    ),
    (
        "tone",
        "linkedin_tone",
        "Executive, concise, data-driven, and ROI-focused",
        "Brand_Style_Guide.pdf, Page 2",
    ),
)


class MemoryBase(DeclarativeBase):
    pass


class BrandMemoryRuleRow(MemoryBase):
    __tablename__ = "brand_memory_rules"
    __table_args__ = (
        UniqueConstraint("brand_name", "category", "key", name="uq_brand_cat_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    brand_name: Mapped[str] = mapped_column(String(80), nullable=False, default="CampaignForge")
    category: Mapped[str] = mapped_column(String(40), nullable=False, default="general")
    key: Mapped[str] = mapped_column(String(100), nullable=False)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(120), nullable=False, default="user_instruction")
    updated_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "brand_name": self.brand_name,
            "category": self.category,
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "updated_at": self.updated_at,
        }


class CampaignLearningRow(MemoryBase):
    """Episodic long-term memory for historical campaign outcomes & A/B insights."""

    __tablename__ = "campaign_learnings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    brand_name: Mapped[str] = mapped_column(String(80), nullable=False, default="CampaignForge")
    platform: Mapped[str] = mapped_column(String(32), nullable=False, default="all")
    topic: Mapped[str] = mapped_column(String(120), nullable=False)
    insight: Mapped[str] = mapped_column(Text, nullable=False)
    outcome_metric: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "brand_name": self.brand_name,
            "platform": self.platform,
            "topic": self.topic,
            "insight": self.insight,
            "outcome_metric": self.outcome_metric,
            "created_at": self.created_at,
        }


class BrandMemoryStore:
    """Two-layer Long-Term Memory: always-on brand policy rules + searchable episodic learnings."""

    def __init__(
        self,
        database_url: str,
        *,
        default_brand_name: str = "CampaignForge",
    ) -> None:
        self.default_brand_name = default_brand_name
        if database_url.startswith("sqlite:///"):
            raw_path = database_url.removeprefix("sqlite:///")
            if raw_path and raw_path != ":memory:":
                Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        connect_args = (
            {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        )
        self.engine = create_engine(database_url, future=True, connect_args=connect_args)
        MemoryBase.metadata.create_all(self.engine)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def upsert_rule(
        self,
        key: str,
        value: str,
        *,
        category: str = "general",
        brand_name: str | None = None,
        source: str = "user_instruction",
    ) -> dict[str, Any]:
        brand = (brand_name or self.default_brand_name).strip()
        clean_cat = category.strip().lower()
        clean_key = key.strip()
        clean_val = value.strip()
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._session_factory() as session:
            stmt = select(BrandMemoryRuleRow).where(
                BrandMemoryRuleRow.brand_name == brand,
                BrandMemoryRuleRow.category == clean_cat,
                BrandMemoryRuleRow.key == clean_key,
            )
            existing = session.scalars(stmt).first()
            if existing is not None:
                existing.value = clean_val
                existing.source = source.strip()
                existing.updated_at = now_iso
                session.commit()
                session.refresh(existing)
                return existing.to_dict()

            row = BrandMemoryRuleRow(
                brand_name=brand,
                category=clean_cat,
                key=clean_key,
                value=clean_val,
                source=source.strip(),
                updated_at=now_iso,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def get_rule(
        self,
        key: str,
        *,
        category: str | None = None,
        brand_name: str | None = None,
    ) -> dict[str, Any] | None:
        brand = (brand_name or self.default_brand_name).strip()
        with self._session_factory() as session:
            stmt = select(BrandMemoryRuleRow).where(
                BrandMemoryRuleRow.brand_name == brand,
                BrandMemoryRuleRow.key == key.strip(),
            )
            if category is not None:
                stmt = stmt.where(BrandMemoryRuleRow.category == category.strip().lower())
            row = session.scalars(stmt).first()
            return row.to_dict() if row is not None else None

    def list_rules(
        self,
        *,
        category: str | None = None,
        brand_name: str | None = None,
    ) -> list[dict[str, Any]]:
        brand = (brand_name or self.default_brand_name).strip()
        with self._session_factory() as session:
            stmt = (
                select(BrandMemoryRuleRow)
                .where(BrandMemoryRuleRow.brand_name == brand)
                .order_by(BrandMemoryRuleRow.category.asc(), BrandMemoryRuleRow.id.asc())
            )
            if category is not None and category.lower() != "all":
                stmt = stmt.where(
                    BrandMemoryRuleRow.category == category.strip().lower()
                )
            return [row.to_dict() for row in session.scalars(stmt).all()]

    def delete_rule(
        self,
        key: str,
        *,
        category: str | None = None,
        brand_name: str | None = None,
    ) -> int:
        brand = (brand_name or self.default_brand_name).strip()
        with self._session_factory() as session:
            stmt = select(BrandMemoryRuleRow).where(
                BrandMemoryRuleRow.brand_name == brand,
                BrandMemoryRuleRow.key == key.strip(),
            )
            if category is not None:
                stmt = stmt.where(BrandMemoryRuleRow.category == category.strip().lower())
            rows = list(session.scalars(stmt).all())
            for row in rows:
                session.delete(row)
            session.commit()
            return len(rows)

    def seed_defaults(self, brand_name: str | None = None) -> list[dict[str, Any]]:
        """Populate baseline brand rules only if no rules exist yet for `brand_name`."""
        brand = (brand_name or self.default_brand_name).strip()
        existing = self.list_rules(brand_name=brand)
        if existing:
            return existing
        seeded: list[dict[str, Any]] = []
        for cat, key, val, src in DEFAULT_BRAND_RULES:
            effective_val = brand if (cat == "visual" and key == "brand_name") else val
            seeded.append(
                self.upsert_rule(
                    key, effective_val, category=cat, brand_name=brand, source=src
                )
            )
        return seeded

    def get_banner_defaults(self, brand_name: str | None = None) -> dict[str, str]:
        """Return validated banner palette & brand name from Long-Term Memory."""
        brand = (brand_name or self.default_brand_name).strip()
        primary = "#0F172A"
        accent = "#3B82F6"
        effective_brand = brand

        p_rule = self.get_rule("primary_hex", category="visual", brand_name=brand)
        if p_rule and _HEX_RE.match(p_rule["value"]):
            primary = p_rule["value"].upper()

        a_rule = self.get_rule("accent_hex", category="visual", brand_name=brand)
        if a_rule and _HEX_RE.match(a_rule["value"]):
            accent = a_rule["value"].upper()

        b_rule = self.get_rule("brand_name", category="visual", brand_name=brand)
        if b_rule and b_rule["value"].strip():
            effective_brand = b_rule["value"].strip()[:40]

        return {
            "brand_name": effective_brand,
            "primary_hex": primary,
            "accent_hex": accent,
        }

    def format_for_prompt(self, brand_name: str | None = None) -> str:
        rules = self.list_rules(brand_name=brand_name)
        if not rules:
            return "No persistent brand memory rules recorded yet."
        lines = [
            f"- [{r['category']}] {r['key']}: {r['value']} (source: {r['source']})"
            for r in rules
        ]
        return "\n".join(lines)

    # --- Episodic Campaign Learnings Layer ---

    def record_learning(
        self,
        topic: str,
        insight: str,
        *,
        platform: str = "all",
        outcome_metric: str | None = None,
        brand_name: str | None = None,
    ) -> dict[str, Any]:
        brand = (brand_name or self.default_brand_name).strip()
        row = CampaignLearningRow(
            brand_name=brand,
            platform=platform.strip().lower() or "all",
            topic=topic.strip(),
            insight=insight.strip(),
            outcome_metric=outcome_metric.strip() if outcome_metric else None,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()
            session.refresh(row)
            return row.to_dict()

    def search_learnings(
        self,
        query: str,
        *,
        platform: str | None = None,
        top_k: int = 5,
        brand_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant episodic campaign insights using metadata pre-filter + BM25 + recency."""
        brand = (brand_name or self.default_brand_name).strip()
        if top_k < 1:
            return []

        with self._session_factory() as session:
            stmt = (
                select(CampaignLearningRow)
                .where(CampaignLearningRow.brand_name == brand)
                .order_by(CampaignLearningRow.id.desc())
            )
            if platform and platform.strip().lower() != "all":
                plat = platform.strip().lower()
                stmt = stmt.where(
                    CampaignLearningRow.platform.in_([plat, "all"])
                )
            rows = [row.to_dict() for row in session.scalars(stmt).all()]

        if not rows:
            return []

        q_tokens = _TOKEN_RE.findall((query or "").lower())
        if not q_tokens:
            return rows[:top_k]

        corpus = [
            _TOKEN_RE.findall(
                f"{r['platform']} {r['topic']} {r['insight']} {r.get('outcome_metric') or ''}".lower()
            )
            or ["_empty_"]
            for r in rows
        ]
        bm25 = BM25Okapi(corpus)
        raw_scores = bm25.get_scores(q_tokens)

        scored: list[tuple[float, dict[str, Any]]] = []
        total = len(rows)
        for idx, (row, b_score) in enumerate(zip(rows, raw_scores)):
            # Rows are ordered newest-first; small recency tie-breaker favors recent learnings.
            recency_bonus = 0.05 * ((total - idx) / max(1, total))
            plat_bonus = (
                0.1
                if platform
                and platform.strip().lower() != "all"
                and row["platform"] == platform.strip().lower()
                else 0.0
            )
            scored.append((float(b_score) + recency_bonus + plat_bonus, row))

        scored.sort(key=lambda item: (-item[0], -item[1]["id"]))
        return [
            {**row, "relevance_score": round(score, 6)}
            for score, row in scored[:top_k]
        ]

    def export_json(self, path: Path, *, brand_name: str | None = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "brand_name": brand_name or self.default_brand_name,
            "rules": self.list_rules(brand_name=brand_name),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def import_json(self, path: Path) -> int:
        data = json.loads(path.read_text(encoding="utf-8"))
        rules = data.get("rules") or []
        count = 0
        for item in rules:
            self.upsert_rule(
                item["key"],
                item["value"],
                category=item.get("category", "general"),
                brand_name=item.get("brand_name"),
                source=item.get("source", "json_import"),
            )
            count += 1
        return count

    def dispose(self) -> None:
        self.engine.dispose()
