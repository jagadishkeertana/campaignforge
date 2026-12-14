import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cf_agent.config import Settings
from cf_agent.publishing.oauth_clients import (
    LinkedInMarketingPublisher,
    MetaGraphInstagramPublisher,
    PublishError,
    YouTubeDataPublisher,
)
from cf_agent.publishing.service import create_app
from cf_agent.publishing.store import PostStore


def test_post_store_migrates_legacy_sqlite_table(tmp_path):
    db_file = tmp_path / "legacy.db"
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TABLE scheduled_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL,
                post_copy TEXT NOT NULL,
                banner_path TEXT NOT NULL,
                scheduled_timestamp TEXT NOT NULL,
                api_payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO scheduled_posts (platform, post_copy, banner_path, scheduled_timestamp, api_payload_json, status, created_at) "
            "VALUES ('linkedin', 'Legacy row', 'banner.png', '2026-01-01T00:00:00Z', '{}', 'queued', '2026-01-01T00:00:00Z')"
        )
        conn.commit()

    store = PostStore(f"sqlite:///{db_file.as_posix()}")
    try:
        rows = store.list_posts()
        assert len(rows) == 1
        assert rows[0]["post_copy"] == "Legacy row"
        assert rows[0]["publish_mode"] == "sandbox"
        assert rows[0]["attempts"] == 0
    finally:
        store.dispose()


def test_fastapi_enqueue_dispatch_and_publish_now(tmp_path):
    banner = tmp_path / "li.png"
    banner.write_bytes(b"png-bytes")
    db_url = f"sqlite:///{(tmp_path / 'queue.db').as_posix()}"
    settings = Settings(output_dir=tmp_path, database_url=db_url, publish_mode="sandbox")

    with TestClient(create_app(settings=settings, enable_scheduler=False)) as client:
        root = client.get("/", follow_redirects=False)
        assert root.status_code == 307
        assert root.headers["location"] == "/docs"

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["publish_mode"] == "sandbox"

        due_resp = client.post(
            "/posts",
            json={
                "platform": "linkedin",
                "post_copy": "Due post should dispatch now.",
                "banner_path": str(banner),
                "scheduled_timestamp": "2020-01-01T09:00:00Z",
                "headline": "Due now",
                "cta": "Book demo",
            },
        )
        assert due_resp.status_code == 201
        due_id = due_resp.json()["id"]

        future_resp = client.post(
            "/posts",
            json={
                "platform": "instagram",
                "post_copy": "Future post stays queued.",
                "banner_path": str(banner),
                "scheduled_timestamp": "2099-01-01T09:00:00Z",
            },
        )
        assert future_resp.status_code == 201
        future_id = future_resp.json()["id"]

        dispatched = client.post("/posts/dispatch")
        assert dispatched.status_code == 200
        assert dispatched.json()["dispatched_count"] == 1
        assert dispatched.json()["posts"][0]["id"] == due_id
        assert dispatched.json()["posts"][0]["status"] == "published"

        queued_only = client.get("/posts?status=queued").json()
        assert queued_only["count"] == 1
        assert queued_only["posts"][0]["id"] == future_id

        now_resp = client.post(f"/posts/{future_id}/publish-now")
        assert now_resp.status_code == 200
        assert now_resp.json()["status"] == "published"
        assert now_resp.json()["external_post_id"] == f"sandbox_instagram_{future_id}"


def test_oauth_publishers_success_and_error_handling():
    li_session = SimpleNamespace(
        post=lambda url, headers=None, json=None, timeout=None: SimpleNamespace(
            status_code=201, headers={"x-restli-id": "urn:li:share:999"}, text=""
        )
    )
    li = LinkedInMarketingPublisher(
        access_token="tok", author_urn="urn:li:organization:1", session=li_session
    )
    li_receipt = li.publish({"id": 1, "post_copy": "Hello LinkedIn"})
    assert li_receipt.external_post_id == "urn:li:share:999"
    assert li_receipt.mode == "live"

    ig_calls = []

    def ig_post(url, data=None, timeout=None):
        ig_calls.append((url, data))
        if url.endswith("/media"):
            return SimpleNamespace(status_code=200, json=lambda: {"id": "cont_1"}, text="")
        return SimpleNamespace(status_code=200, json=lambda: {"id": "media_2"}, text="")

    ig = MetaGraphInstagramPublisher(
        access_token="ig_tok",
        account_id="acct_1",
        public_image_base_url="https://cdn.example.com/banners",
        session=SimpleNamespace(post=ig_post),
    )
    ig_receipt = ig.publish(
        {"id": 2, "post_copy": "Hello IG", "banner_path": "outputs/banners/ig.png"}
    )
    assert ig_receipt.external_post_id == "media_2"
    assert ig_calls[0][1]["image_url"] == "https://cdn.example.com/banners/ig.png"

    yt_err_session = SimpleNamespace(
        post=lambda url, headers=None, json=None, timeout=None: SimpleNamespace(
            status_code=401, text="Unauthorized"
        )
    )
    yt = YouTubeDataPublisher(access_token="bad", channel_id="ch_1", session=yt_err_session)
    with pytest.raises(PublishError, match="401"):
        yt.publish({"id": 3, "post_copy": "Video update", "headline": "Launch"})
