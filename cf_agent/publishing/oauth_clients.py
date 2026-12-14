"""OAuth-ready LinkedIn Marketing, Meta Instagram Graph, YouTube Data, and Sandbox publishers."""
from dataclasses import dataclass
from typing import Any, Protocol

import requests

from cf_agent.config import Settings


class PublishError(RuntimeError):
    """Raised when publishing fails due to missing OAuth config or API errors."""


@dataclass(frozen=True)
class PublishReceipt:
    platform: str
    external_post_id: str
    mode: str
    raw_response: dict[str, Any]


class PlatformPublisher(Protocol):
    def publish(self, post: dict[str, Any]) -> PublishReceipt:
        ...


class SandboxPublisher:
    """Zero-cost local simulator for all three social platforms."""

    def publish(self, post: dict[str, Any]) -> PublishReceipt:
        platform = post["platform"]
        post_id = post["id"]
        return PublishReceipt(
            platform=platform,
            external_post_id=f"sandbox_{platform}_{post_id}",
            mode="sandbox",
            raw_response={
                "simulated": True,
                "platform": platform,
                "banner_path": post["banner_path"],
            },
        )


class LinkedInMarketingPublisher:
    """OAuth Bearer client for LinkedIn Posts API (https://api.linkedin.com/rest/posts)."""

    def __init__(
        self,
        *,
        access_token: str,
        author_urn: str,
        timeout_s: float = 30.0,
        session: Any | None = None,
    ) -> None:
        self._token = access_token
        self._author_urn = author_urn
        self._timeout_s = timeout_s
        self._session = session or requests

    def publish(self, post: dict[str, Any]) -> PublishReceipt:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "X-Restli-Protocol-Version": "2.0.0",
            "LinkedIn-Version": "202501",
        }
        payload = {
            "author": self._author_urn,
            "commentary": post["post_copy"],
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED"},
            "lifecycleState": "PUBLISHED",
        }
        try:
            resp = self._session.post(
                "https://api.linkedin.com/rest/posts",
                headers=headers,
                json=payload,
                timeout=self._timeout_s,
            )
        except Exception as exc:
            raise PublishError(f"LinkedIn request failed: {exc}") from exc

        if resp.status_code not in (200, 201):
            raise PublishError(f"LinkedIn API error {resp.status_code}: {(resp.text or '')[:250]}")

        ext_id = resp.headers.get("x-restli-id") or f"li_{post['id']}"
        return PublishReceipt(
            platform="linkedin",
            external_post_id=ext_id,
            mode="live",
            raw_response={"status_code": resp.status_code, "id": ext_id},
        )


class MetaGraphInstagramPublisher:
    """OAuth client for Instagram Graph API 2-step media container + publish."""

    def __init__(
        self,
        *,
        access_token: str,
        account_id: str,
        public_image_base_url: str,
        timeout_s: float = 30.0,
        session: Any | None = None,
    ) -> None:
        self._token = access_token
        self._account_id = account_id
        self._base_url = public_image_base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._session = session or requests

    def publish(self, post: dict[str, Any]) -> PublishReceipt:
        filename = post["banner_path"].replace("\\", "/").split("/")[-1]
        image_url = f"{self._base_url}/{filename}"
        base = f"https://graph.facebook.com/v21.0/{self._account_id}"
        try:
            container = self._session.post(
                f"{base}/media",
                data={
                    "image_url": image_url,
                    "caption": post["post_copy"],
                    "access_token": self._token,
                },
                timeout=self._timeout_s,
            )
            if container.status_code not in (200, 201):
                raise PublishError(
                    f"Instagram media creation error {container.status_code}: {(container.text or '')[:250]}"
                )
            creation_id = container.json()["id"]
            pub = self._session.post(
                f"{base}/media_publish",
                data={"creation_id": creation_id, "access_token": self._token},
                timeout=self._timeout_s,
            )
            if pub.status_code not in (200, 201):
                raise PublishError(
                    f"Instagram publish error {pub.status_code}: {(pub.text or '')[:250]}"
                )
            media_id = str(pub.json().get("id") or creation_id)
        except PublishError:
            raise
        except Exception as exc:
            raise PublishError(f"Instagram Graph request failed: {exc}") from exc

        return PublishReceipt(
            platform="instagram",
            external_post_id=media_id,
            mode="live",
            raw_response={"creation_id": creation_id, "media_id": media_id},
        )


class YouTubeDataPublisher:
    """OAuth Bearer client for YouTube Data API v3."""

    def __init__(
        self,
        *,
        access_token: str,
        channel_id: str,
        timeout_s: float = 30.0,
        session: Any | None = None,
    ) -> None:
        self._token = access_token
        self._channel_id = channel_id
        self._timeout_s = timeout_s
        self._session = session or requests

    def publish(self, post: dict[str, Any]) -> PublishReceipt:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload = {
            "snippet": {
                "channelId": self._channel_id,
                "title": post.get("headline") or "CampaignForge Launch Update",
                "description": post["post_copy"],
            },
            "status": {"privacyStatus": "public"},
        }
        try:
            resp = self._session.post(
                "https://www.googleapis.com/youtube/v3/playlists?part=snippet,status",
                headers=headers,
                json=payload,
                timeout=self._timeout_s,
            )
        except Exception as exc:
            raise PublishError(f"YouTube Data API request failed: {exc}") from exc

        if resp.status_code not in (200, 201):
            raise PublishError(f"YouTube API error {resp.status_code}: {(resp.text or '')[:250]}")

        data = resp.json()
        ext_id = str(data.get("id") or f"yt_{post['id']}")
        return PublishReceipt(
            platform="youtube",
            external_post_id=ext_id,
            mode="live",
            raw_response=data,
        )


class LiveOAuthPublisherRouter:
    """Dispatches posts to LinkedIn, Instagram Graph, or YouTube Data OAuth clients."""

    def __init__(self, settings: Settings, session: Any | None = None) -> None:
        self._settings = settings
        self._session = session

    def publish(self, post: dict[str, Any]) -> PublishReceipt:
        platform = post["platform"]
        if platform == "linkedin":
            token = self._settings.secret_value("linkedin_access_token")
            urn = self._settings.linkedin_author_urn
            if not token or not urn:
                raise PublishError("Live LinkedIn publishing requires LINKEDIN_ACCESS_TOKEN and LINKEDIN_AUTHOR_URN.")
            return LinkedInMarketingPublisher(
                access_token=token, author_urn=urn, session=self._session
            ).publish(post)

        if platform == "instagram":
            token = self._settings.secret_value("instagram_access_token")
            acct = self._settings.instagram_account_id
            base_url = self._settings.instagram_public_image_base_url
            if not token or not acct or not base_url:
                raise PublishError(
                    "Live Instagram publishing requires INSTAGRAM_ACCESS_TOKEN, "
                    "INSTAGRAM_ACCOUNT_ID, and INSTAGRAM_PUBLIC_IMAGE_BASE_URL."
                )
            return MetaGraphInstagramPublisher(
                access_token=token,
                account_id=acct,
                public_image_base_url=base_url,
                session=self._session,
            ).publish(post)

        if platform == "youtube":
            token = self._settings.secret_value("youtube_access_token")
            channel = self._settings.youtube_channel_id
            if not token or not channel:
                raise PublishError("Live YouTube publishing requires YOUTUBE_ACCESS_TOKEN and YOUTUBE_CHANNEL_ID.")
            return YouTubeDataPublisher(
                access_token=token, channel_id=channel, session=self._session
            ).publish(post)

        raise PublishError(f"Unsupported platform: {platform}")


def build_publisher(settings: Settings) -> PlatformPublisher:
    if settings.publish_mode == "live":
        return LiveOAuthPublisherRouter(settings)
    return SandboxPublisher()
