"""Unit tests for the Stage 5 TikTok publisher (``src.publisher``)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import config, publisher
from src.exceptions import PublisherAuthError, PublisherError


class _FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, status_code: int, json_body: object | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._json_body = json_body
        self.text = text

    def json(self) -> object:
        if self._json_body is None:
            raise ValueError("no json")
        return self._json_body


def _token_response(**overrides: object) -> dict:
    base: dict = {
        "access_token": "at-123",
        "refresh_token": "rt-123",
        "open_id": "open-123",
        "expires_in": 86400,
    }
    base.update(overrides)
    return base


class AuthorizationUrlTests(unittest.TestCase):
    """Authorization URL construction and code extraction."""

    def test_builds_url_with_generated_state(self) -> None:
        with patch.dict(os.environ, {"TIKTOK_CLIENT_KEY": "ck123"}, clear=False), \
             patch.object(config, "TIKTOK_REDIRECT_URI", "https://example.com/callback"):
            url, state = publisher.build_authorization_url()
        self.assertIn("client_key=ck123", url)
        self.assertIn("response_type=code", url)
        self.assertIn("scope=video.publish%2Cvideo.upload", url)
        self.assertIn("redirect_uri=https%3A%2F%2Fexample.com%2Fcallback", url)
        self.assertIn(f"state={state}", url)
        self.assertTrue(state)

    def test_uses_provided_state(self) -> None:
        with patch.dict(os.environ, {"TIKTOK_CLIENT_KEY": "ck123"}, clear=False), \
             patch.object(config, "TIKTOK_REDIRECT_URI", "https://example.com/callback"):
            url, state = publisher.build_authorization_url(state="fixed-state")
        self.assertEqual(state, "fixed-state")
        self.assertIn("state=fixed-state", url)

    def test_raises_when_client_key_missing(self) -> None:
        with patch.dict(os.environ, {"TIKTOK_CLIENT_KEY": ""}, clear=False):
            with self.assertRaises(PublisherAuthError):
                publisher.build_authorization_url()

    def test_extract_code_from_raw_code(self) -> None:
        self.assertEqual(publisher._extract_code("plain-code"), "plain-code")

    def test_extract_code_from_callback_url_decodes(self) -> None:
        url = "https://example.com/callback?code=abc%2Adef%21&scopes=video.publish"
        self.assertEqual(publisher._extract_code(url), "abc*def!")

    def test_extract_code_raises_without_code(self) -> None:
        with self.assertRaises(PublisherAuthError):
            publisher._extract_code("https://example.com/callback?scopes=x")


class EnvPersistenceTests(unittest.TestCase):
    """``.env`` token persistence."""

    def test_updates_existing_key_preserving_others(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "TIKTOK_CLIENT_KEY=ck\nTIKTOK_REFRESH_TOKEN=old\nTIKTOK_CLIENT_SECRET=cs\n",
                encoding="utf-8",
            )
            with patch.object(config, "PROJECT_ROOT", root):
                publisher._update_env_file("TIKTOK_REFRESH_TOKEN", "new-token")
            content = (root / ".env").read_text(encoding="utf-8")
        self.assertIn("TIKTOK_REFRESH_TOKEN=new-token", content)
        self.assertIn("TIKTOK_CLIENT_KEY=ck", content)
        self.assertIn("TIKTOK_CLIENT_SECRET=cs", content)
        self.assertNotIn("old", content)

    def test_appends_key_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("TIKTOK_CLIENT_KEY=ck\n", encoding="utf-8")
            with patch.object(config, "PROJECT_ROOT", root):
                publisher._update_env_file("TIKTOK_REFRESH_TOKEN", "new-token")
            content = (root / ".env").read_text(encoding="utf-8")
        self.assertIn("TIKTOK_REFRESH_TOKEN=new-token", content)


class ExchangeCodeTests(unittest.TestCase):
    """Authorization-code exchange."""

    def test_exchange_success_and_saves_env(self) -> None:
        fake = _FakeResponse(200, _token_response())
        with patch.dict(
            os.environ,
            {"TIKTOK_CLIENT_KEY": "ck", "TIKTOK_CLIENT_SECRET": "cs"},
            clear=False,
        ), patch.object(config, "TIKTOK_REDIRECT_URI", "https://example.com/callback"), \
             patch("src.publisher.requests.post", return_value=fake) as post, \
             patch.object(publisher, "_update_env_file") as updater:
            data = publisher.exchange_code_for_tokens("code%2A1")
            self.assertEqual(data["access_token"], "at-123")
            updater.assert_called_once_with("TIKTOK_REFRESH_TOKEN", "rt-123")
            self.assertEqual(os.environ["TIKTOK_REFRESH_TOKEN"], "rt-123")
            # Verify the code was URL-decoded before being sent.
            sent = post.call_args.kwargs["data"]
            self.assertEqual(sent["code"], "code*1")
            self.assertEqual(sent["grant_type"], "authorization_code")

    def test_exchange_raises_on_api_error(self) -> None:
        fake = _FakeResponse(400, {"error": "invalid_grant", "error_description": "bad code"})
        with patch.dict(
            os.environ,
            {"TIKTOK_CLIENT_KEY": "ck", "TIKTOK_CLIENT_SECRET": "cs"},
            clear=False,
        ), patch.object(config, "TIKTOK_REDIRECT_URI", "https://example.com/callback"), \
             patch("src.publisher.requests.post", return_value=fake):
            with self.assertRaises(PublisherAuthError):
                publisher.exchange_code_for_tokens("bad-code")


class RefreshAccessTokenTests(unittest.TestCase):
    """Refresh-token flow."""

    def test_refresh_success(self) -> None:
        fake = _FakeResponse(200, _token_response())
        with patch.dict(
            os.environ,
            {"TIKTOK_CLIENT_KEY": "ck", "TIKTOK_CLIENT_SECRET": "cs", "TIKTOK_REFRESH_TOKEN": "rt-old"},
            clear=False,
        ), patch("src.publisher.requests.post", return_value=fake) as post:
            token = publisher.refresh_access_token()
        self.assertEqual(token, "at-123")
        sent = post.call_args.kwargs["data"]
        self.assertEqual(sent["grant_type"], "refresh_token")
        self.assertEqual(sent["refresh_token"], "rt-old")

    def test_refresh_rotates_token(self) -> None:
        fake = _FakeResponse(200, _token_response(refresh_token="rt-new"))
        with patch.dict(
            os.environ,
            {"TIKTOK_CLIENT_KEY": "ck", "TIKTOK_CLIENT_SECRET": "cs", "TIKTOK_REFRESH_TOKEN": "rt-old"},
            clear=False,
        ), patch("src.publisher.requests.post", return_value=fake), \
             patch.object(publisher, "_update_env_file") as updater:
            publisher.refresh_access_token()
        updater.assert_called_once_with("TIKTOK_REFRESH_TOKEN", "rt-new")

    def test_refresh_raises_when_token_missing(self) -> None:
        with patch.dict(
            os.environ,
            {"TIKTOK_CLIENT_KEY": "ck", "TIKTOK_CLIENT_SECRET": "cs", "TIKTOK_REFRESH_TOKEN": ""},
            clear=False,
        ):
            with self.assertRaises(PublisherAuthError):
                publisher.refresh_access_token()


class PublishVideoTests(unittest.TestCase):
    """Two-step direct-upload flow."""

    def _init_response(self) -> _FakeResponse:
        return _FakeResponse(
            200,
            {
                "error": {"code": "ok"},
                "data": {"publish_id": "pub-1", "upload_url": "https://upload.example.com/x"},
            },
        )

    def test_publish_success_two_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.mp4"
            video.write_bytes(b"x" * 100)

            init_fake = self._init_response()
            put_fake = _FakeResponse(201)

            with patch.object(publisher, "refresh_access_token", return_value="at-1"), \
                 patch("src.publisher.requests.post", return_value=init_fake) as post, \
                 patch("src.publisher.requests.put", return_value=put_fake) as put:
                publish_id = publisher.publish_video(video, "My title")

        self.assertEqual(publish_id, "pub-1")

        # Verify init JSON body.
        init_body = post.call_args.kwargs["json"]
        self.assertEqual(init_body["post_info"]["title"], "My title")
        self.assertEqual(init_body["post_info"]["privacy_level"], "SELF_ONLY")
        self.assertEqual(init_body["source_info"]["source"], "FILE_UPLOAD")
        self.assertEqual(init_body["source_info"]["video_size"], 100)
        self.assertEqual(init_body["source_info"]["total_chunk_count"], 1)

        # Verify binary upload headers.
        put_headers = put.call_args.kwargs["headers"]
        self.assertEqual(put_headers["Content-Type"], "video/mp4")
        self.assertEqual(put_headers["Content-Length"], "100")
        self.assertEqual(put_headers["Content-Range"], "bytes 0-99/100")

    def test_publish_raises_on_init_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.mp4"
            video.write_bytes(b"x" * 100)
            fake = _FakeResponse(200, {"error": {"code": "access_token_invalid", "message": "bad"}})
            with patch.object(publisher, "refresh_access_token", return_value="at-1"), \
                 patch("src.publisher.requests.post", return_value=fake):
                with self.assertRaises(PublisherError):
                    publisher.publish_video(video, "title")

    def test_publish_raises_when_file_missing(self) -> None:
        with patch.object(publisher, "refresh_access_token", return_value="at-1"):
            with self.assertRaises(PublisherError):
                publisher.publish_video(Path("/nonexistent/v.mp4"), "title")


class BuildCaptionTests(unittest.TestCase):
    """Caption formatting."""

    def test_caption_includes_hashtags_and_caps(self) -> None:
        caption = publisher.build_caption({"hook_text": "GTA 6 НА СЛАБКОМУ НОУТІ"})
        self.assertIn("#gta6", caption)
        self.assertLessEqual(len(caption), 150)

    def test_caption_truncates_long_hook(self) -> None:
        caption = publisher.build_caption({"hook_text": "х" * 200})
        self.assertLessEqual(len(caption), 150)


if __name__ == "__main__":
    unittest.main()
