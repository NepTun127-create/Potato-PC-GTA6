"""Stage 5 — TikTok Content Posting API v2 integration and OAuth2 lifecycle.

This module handles the full TikTok publishing flow for the Potato PC
Benchmark pipeline:

* OAuth2 authorization-URL construction and authorization-code exchange;
* refresh-token lifecycle (including rotation persistence into ``.env``);
* direct ``FILE_UPLOAD`` video publishing via the two-step init/upload flow;
* caption formatting and a small CLI for one-time OAuth setup and manual
  testing.

It reuses the shared configuration, exception hierarchy, and logging style
established in earlier stages.
"""

from __future__ import annotations

import argparse
import logging
import os
import secrets
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlencode, urlparse

import requests

from . import config
from .exceptions import PublisherAuthError, PublisherError

logger = logging.getLogger(__name__)

# Placeholder values that must be rejected as missing credentials.
_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "",
        "your_client_key",
        "your_client_secret",
        "your_refresh_token",
        "changeme",
        "change_me",
        "placeholder",
        "xxx",
    }
)

# Maximum caption length enforced by TikTok.
_CAPTION_MAX_CHARS: int = 150

# Hashtags appended to every generated caption.
_CAPTION_HASHTAGS: str = "#gta6 #pcgaming #меми #геймінг #potatopc"


def _require_env(name: str) -> str:
    """Return a validated environment value or raise :class:`PublisherAuthError`."""
    value: str | None = config.get_api_key(name)
    normalized: str = (value or "").strip()
    if normalized.lower() in _PLACEHOLDER_VALUES:
        raise PublisherAuthError(
            f"{name} is missing or still a placeholder. Set it in the root .env file."
        )
    return normalized


def _update_env_file(key: str, value: str) -> None:
    """Persist ``key=value`` into the root ``.env`` file, preserving other lines."""
    env_path: Path = config.PROJECT_ROOT / ".env"
    if not env_path.is_file():
        logger.warning(".env not found at %s; skipping persistence.", env_path)
        return

    lines: list[str] = env_path.read_text(encoding="utf-8").splitlines()
    prefix: str = f"{key}="
    updated: bool = False
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            lines[index] = f"{key}={value}"
            updated = True
            break

    if not updated:
        lines.append(f"{key}={value}")

    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_authorization_url(state: str | None = None) -> tuple[str, str]:
    """Build a TikTok v2 OAuth2 authorization URL.

    Args:
        state: Optional CSRF-protection state token. A random URL-safe token
            is generated when omitted.

    Returns:
        A ``(auth_url, state)`` tuple.

    Raises:
        PublisherAuthError: If ``TIKTOK_CLIENT_KEY`` or ``TIKTOK_REDIRECT_URI``
            is missing/invalid.
    """
    client_key: str = _require_env("TIKTOK_CLIENT_KEY")
    redirect_uri: str = config.TIKTOK_REDIRECT_URI.strip()
    if not redirect_uri:
        raise PublisherAuthError("TIKTOK_REDIRECT_URI is missing or empty.")

    if state is None:
        state = secrets.token_urlsafe(16)

    query: str = urlencode(
        {
            "client_key": client_key,
            "scope": config.TIKTOK_SCOPES,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "state": state,
        }
    )
    return f"{config.TIKTOK_AUTH_URL}?{query}", state


def _extract_code(code_or_url: str) -> str:
    """Extract and URL-decode an authorization code from a raw code or callback URL."""
    raw: str = code_or_url.strip()
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        query: dict[str, list[str]] = parse_qs(parsed.query)
        codes: list[str] = query.get("code", [])
        if not codes:
            raise PublisherAuthError("No 'code' query parameter found in the callback URL.")
        raw = codes[0]
    return unquote(raw)


def exchange_code_for_tokens(
    code_or_url: str, save_to_env: bool = True
) -> dict[str, Any]:
    """Exchange an authorization code for TikTok access/refresh tokens.

    Args:
        code_or_url: A raw authorization code or a full redirected callback URL.
        save_to_env: Persist the refresh token into ``.env`` when ``True``.

    Returns:
        The parsed token response dictionary.

    Raises:
        PublisherAuthError: On missing credentials or an API error response.
    """
    client_key: str = _require_env("TIKTOK_CLIENT_KEY")
    client_secret: str = _require_env("TIKTOK_CLIENT_SECRET")
    code: str = _extract_code(code_or_url)

    payload: dict[str, str] = {
        "client_key": client_key,
        "client_secret": client_secret,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": config.TIKTOK_REDIRECT_URI,
    }

    response = requests.post(
        config.TIKTOK_TOKEN_URL,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )

    try:
        data: dict[str, Any] = response.json()
    except ValueError as exc:
        raise PublisherAuthError(
            f"TikTok token endpoint returned non-JSON (HTTP {response.status_code})."
        ) from exc

    if response.status_code != 200 or "access_token" not in data:
        error_code: Any = data.get("error", data.get("error_code", "unknown"))
        error_msg: Any = data.get("error_description", data.get("message", data))
        raise PublisherAuthError(
            f"Token exchange failed (HTTP {response.status_code}, "
            f"error={error_code}): {error_msg}"
        )

    required: tuple[str, ...] = ("access_token", "refresh_token", "open_id", "expires_in")
    missing: list[str] = [key for key in required if key not in data]
    if missing:
        raise PublisherAuthError(f"Token response missing required fields: {missing}")

    refresh_token: str = str(data["refresh_token"])
    if save_to_env:
        _update_env_file("TIKTOK_REFRESH_TOKEN", refresh_token)
        os.environ["TIKTOK_REFRESH_TOKEN"] = refresh_token
        logger.info("Saved TIKTOK_REFRESH_TOKEN to .env.")

    logger.info("Token exchange succeeded (open_id=%s).", data["open_id"])
    return data


def refresh_access_token(
    refresh_token: str | None = None, save_to_env: bool = True
) -> str:
    """Refresh the TikTok access token and return the fresh value.

    Args:
        refresh_token: Optional explicit refresh token; read from config when
            omitted.
        save_to_env: Persist a rotated refresh token into ``.env`` when ``True``.

    Returns:
        The fresh ``access_token`` string.

    Raises:
        PublisherAuthError: If no refresh token is available or the API errors.
    """
    client_key: str = _require_env("TIKTOK_CLIENT_KEY")
    client_secret: str = _require_env("TIKTOK_CLIENT_SECRET")

    if refresh_token is None:
        refresh_token = config.get_api_key("TIKTOK_REFRESH_TOKEN")
    if not refresh_token or refresh_token.strip().lower() in _PLACEHOLDER_VALUES:
        raise PublisherAuthError(
            "TIKTOK_REFRESH_TOKEN is missing. Run the OAuth2 setup first."
        )
    refresh_token = refresh_token.strip()

    payload: dict[str, str] = {
        "client_key": client_key,
        "client_secret": client_secret,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }

    response = requests.post(
        config.TIKTOK_TOKEN_URL,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )

    try:
        data: dict[str, Any] = response.json()
    except ValueError as exc:
        raise PublisherAuthError(
            f"TikTok token endpoint returned non-JSON (HTTP {response.status_code})."
        ) from exc

    if response.status_code != 200 or "access_token" not in data:
        error_code: Any = data.get("error", data.get("error_code", "unknown"))
        error_msg: Any = data.get("error_description", data.get("message", data))
        raise PublisherAuthError(
            f"Token refresh failed (HTTP {response.status_code}, "
            f"error={error_code}): {error_msg}"
        )

    access_token: str = str(data["access_token"])

    new_refresh: Any = data.get("refresh_token")
    if new_refresh and str(new_refresh) != refresh_token:
        logger.info("TikTok rotated the refresh token; persisting the new value.")
        if save_to_env:
            _update_env_file("TIKTOK_REFRESH_TOKEN", str(new_refresh))
            os.environ["TIKTOK_REFRESH_TOKEN"] = str(new_refresh)

    return access_token


def build_caption(scenario: Mapping[str, Any]) -> str:
    """Format a TikTok caption from a scenario, capped at 150 characters."""
    hook: str = str(scenario.get("hook_text", "")).strip()
    caption: str = f"{hook} {_CAPTION_HASHTAGS}".strip()
    return caption[:_CAPTION_MAX_CHARS]


def publish_video(
    video_path: Path, title: str, privacy_level: str = config.TIKTOK_DEFAULT_PRIVACY
) -> str:
    """Publish a video to TikTok via the two-step direct-upload flow.

    Args:
        video_path: Path to the local ``.mp4`` file to upload.
        title: Caption/title for the post (truncated to 150 chars).
        privacy_level: TikTok privacy level (default ``SELF_ONLY``).

    Returns:
        The TikTok ``publish_id``.

    Raises:
        PublisherError: On upload/API failures.
        PublisherAuthError: On authentication failures.
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise PublisherError(f"Video file not found: {video_path}")
    video_size: int = video_path.stat().st_size
    if video_size <= 0:
        raise PublisherError(f"Video file is empty: {video_path}")

    access_token: str = refresh_access_token()
    headers: dict[str, str] = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
    }

    # Step 1: initialize the upload session.
    init_body: dict[str, Any] = {
        "post_info": {
            "title": title[:150],
            "privacy_level": privacy_level,
            "disable_duet": False,
            "disable_comment": False,
            "disable_stitch": False,
        },
        "source_info": {
            "source": "FILE_UPLOAD",
            "video_size": video_size,
            "chunk_size": video_size,
            "total_chunk_count": 1,
        },
    }

    init_response = requests.post(
        config.TIKTOK_PUBLISH_INIT_URL,
        headers=headers,
        json=init_body,
        timeout=30,
    )

    try:
        init_data: dict[str, Any] = init_response.json()
    except ValueError as exc:
        raise PublisherError(
            f"TikTok publish init returned non-JSON (HTTP {init_response.status_code})."
        ) from exc

    error_code: Any = init_data.get("error", {}).get("code", "ok")
    if init_response.status_code != 200 or error_code != "ok":
        error_msg: Any = init_data.get("error", {}).get("message", init_data)
        raise PublisherError(
            f"TikTok publish init failed (HTTP {init_response.status_code}, "
            f"error={error_code}): {error_msg}"
        )

    publish_id: str = str(init_data["data"]["publish_id"])
    upload_url: str = str(init_data["data"]["upload_url"])

    # Step 2: stream the binary payload to the signed upload URL.
    with video_path.open("rb") as handle:
        upload_response = requests.put(
            upload_url,
            data=handle,
            headers={
                "Content-Type": "video/mp4",
                "Content-Length": str(video_size),
                "Content-Range": f"bytes 0-{video_size - 1}/{video_size}",
            },
            timeout=120,
        )

    if upload_response.status_code not in (200, 201):
        raise PublisherError(
            f"TikTok binary upload failed (HTTP {upload_response.status_code}): "
            f"{upload_response.text[:500]}"
        )

    logger.info("Published video (publish_id=%s).", publish_id)
    return publish_id


def fetch_publish_status(
    publish_id: str, access_token: str | None = None
) -> dict[str, Any]:
    """Fetch the publish status for a ``publish_id``.

    On success the returned ``data`` contains ``status`` and, once the video
    is fully processed, the public ``video_id``.

    Args:
        publish_id: The TikTok ``publish_id`` returned by :func:`publish_video`.
        access_token: Optional access token; refreshed when omitted.

    Returns:
        The parsed ``data`` object from the status endpoint.

    Raises:
        PublisherError: On API errors.
        PublisherAuthError: On authentication failures.
    """
    if access_token is None:
        access_token = refresh_access_token()

    response = requests.post(
        config.TIKTOK_PUBLISH_STATUS_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        },
        json={"publish_id": publish_id},
        timeout=30,
    )

    try:
        payload: dict[str, Any] = response.json()
    except ValueError as exc:
        raise PublisherError(
            f"TikTok publish status returned non-JSON (HTTP {response.status_code})."
        ) from exc

    error_code: Any = payload.get("error", {}).get("code", "ok")
    if response.status_code != 200 or error_code != "ok":
        error_msg: Any = payload.get("error", {}).get("message", payload)
        raise PublisherError(
            f"TikTok publish status failed (HTTP {response.status_code}, "
            f"error={error_code}): {error_msg}"
        )

    return payload.get("data", {})


def publish_video_with_video_id(
    video_path: Path, caption: str
) -> tuple[str, str | None]:
    """Publish a video and best-effort capture its public ``video_id``.

    The ``video_id`` is only available after TikTok finishes processing, so
    this performs a single best-effort status fetch. Failures here never
    invalidate an already-uploaded video.

    Args:
        video_path: Path to the local ``.mp4`` file.
        caption: Caption/title for the post.

    Returns:
        A ``(publish_id, video_id)`` tuple; ``video_id`` is ``None`` when the
        status fetch fails or the video is not yet processed.
    """
    publish_id: str = publish_video(video_path, caption)
    video_id: str | None = None
    try:
        data: dict[str, Any] = fetch_publish_status(publish_id)
        video_id = data.get("video_id") or None
        if video_id:
            logger.info("Captured video_id=%s for publish_id=%s.", video_id, publish_id)
        else:
            logger.info(
                "Publish status for %s has no video_id yet (status=%s).",
                publish_id,
                data.get("status"),
            )
    except (PublisherError, PublisherAuthError) as exc:
        logger.warning(
            "Could not fetch video_id for publish_id=%s (video already uploaded): %s",
            publish_id,
            exc,
        )
    return publish_id, video_id


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="publisher",
        description="TikTok OAuth2 setup and manual video publishing.",
    )
    parser.add_argument(
        "--auth-url",
        action="store_true",
        help="Print the browser authorization URL and setup instructions.",
    )
    parser.add_argument(
        "--exchange-code",
        metavar="CODE_OR_URL",
        help="Exchange an authorization code (or callback URL) for tokens.",
    )
    parser.add_argument(
        "--video",
        metavar="PATH",
        help="Upload a single video file for manual testing.",
    )
    parser.add_argument(
        "--title",
        metavar="TEXT",
        default="Potato PC Benchmark",
        help="Caption/title for the uploaded video.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the publisher as a CLI command.

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args: argparse.Namespace = _build_arg_parser().parse_args(argv)

    try:
        if args.auth_url:
            auth_url, state = build_authorization_url()
            print("Open this URL in your browser and authorize the app:")
            print(auth_url)
            print()
            print("After authorizing, TikTok redirects to your callback URL.")
            print("Copy the ENTIRE redirected URL (or just the 'code' value)")
            print("and run:")
            print("  uv run python -m src.publisher --exchange-code '<CODE_OR_URL>'")
            print()
            print(f"(state token: {state})")
            return 0

        if args.exchange_code:
            data = exchange_code_for_tokens(args.exchange_code)
            logger.info("Tokens received. open_id=%s", data.get("open_id"))
            return 0

        if args.video:
            publish_id = publish_video(Path(args.video), args.title)
            logger.info("Published video with publish_id=%s", publish_id)
            return 0

        _build_arg_parser().print_help()
        return 0
    except (PublisherError, PublisherAuthError) as exc:
        logger.error("Publisher failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
