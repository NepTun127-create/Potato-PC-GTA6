"""Unit tests for the Stage 3 AI content planner (``src.planner``)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

from src import critic
from src import config
from src import database
from src import planner


class _FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(
        self,
        status_code: int,
        text: str = "",
        json_body: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.text = text
        self._json_body = json_body
        self.headers = headers or {}

    def json(self) -> object:
        if self._json_body is not None:
            return self._json_body
        return json.loads(self.text)


def _envelope(content: str) -> dict:
    """Wrap assistant content in a realistic OpenRouter JSON envelope."""
    return {"choices": [{"message": {"content": content}}]}


def _valid_item(
    hook: str = "GTA 6 НА СЛАБКОМУ НОУТІ",
    spec: str = "Intel Celeron, 4 ГБ RAM",
    loop: str = "panic_sweat.mp4",
    fps_start: int = 60,
    fps_end: float = 0.4,
) -> dict:
    return {
        "hook_text": hook,
        "spec_text": spec,
        "loop_tag": loop,
        "fps_start": fps_start,
        "fps_end": fps_end,
    }


def _passing_verdicts(count: int) -> list[critic.CriticVerdict]:
    """Build ``count`` passing critic verdicts for self-correction tests."""
    return [
        critic.CriticVerdict(
            index=i,
            humor_score=9.0,
            ukrainian_score=9.0,
            contrast_score=9.0,
            feedback="Чудовий сценарій.",
        )
        for i in range(count)
    ]


class EnsureContentPlanTests(unittest.TestCase):
    """Orchestration: threshold skip and force override."""

    @patch("src.planner.requests.post")
    @patch("src.planner.database.count_planned_items", return_value=2)
    @patch("src.planner.database.init_db")
    def test_skips_api_when_queue_sufficient(
        self, mock_init, mock_count, mock_post
    ) -> None:
        result = planner.ensure_content_plan(min_threshold=2, batch_size=7, force=False)
        self.assertEqual(result, 0)
        mock_init.assert_called_once()
        mock_count.assert_called_once()
        mock_post.assert_not_called()

    @patch("src.planner._discover_free_text_models", return_value=())
    @patch("src.planner.database.insert_scenarios", return_value=3)
    @patch("src.critic.evaluate_scenarios_batch")
    @patch("src.planner.requests.post")
    @patch("src.planner.database.count_planned_items", return_value=2)
    @patch("src.planner.database.init_db")
    @patch("src.planner._get_api_key", return_value="test-key")
    def test_force_bypasses_threshold(
        self,
        mock_key,
        mock_init,
        mock_count,
        mock_post,
        mock_critic,
        mock_insert,
        mock_discover,
    ) -> None:
        payload = [_valid_item(), _valid_item(), _valid_item()]
        mock_post.return_value = _FakeResponse(
            200, json_body=_envelope(json.dumps(payload))
        )
        mock_critic.return_value = _passing_verdicts(3)

        result = planner.ensure_content_plan(min_threshold=2, batch_size=3, force=True)

        self.assertEqual(result, 3)
        mock_post.assert_called_once()
        mock_insert.assert_called_once()


class DatabaseIntegrationTests(unittest.TestCase):
    """Sanitized scenarios are persisted into an isolated SQLite database."""

    def test_clean_json_inserts_into_temp_db(self) -> None:
        raw = [
            _valid_item(),
            _valid_item(
                hook="НОУТБУК ГОРИТЬ",
                spec="Охолодження — пакет льоду",
                loop="laptop_fire.mp4",
                fps_start=45,
                fps_end=1.2,
            ),
        ]
        scenarios = planner._sanitize_scenarios(raw)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            database.init_db(db_path)
            inserted = database.insert_scenarios(scenarios, db_path)

            self.assertEqual(inserted, 2)
            self.assertEqual(database.count_planned_items(db_path), 2)


class JsonExtractionTests(unittest.TestCase):
    """Robust parsing of loosely-formatted LLM output."""

    def test_clean_json_array(self) -> None:
        data = planner._extract_json_array(json.dumps([_valid_item()]))
        self.assertEqual(len(data), 1)

    def test_markdown_fence_json(self) -> None:
        text = "```json\n" + json.dumps([_valid_item()]) + "\n```"
        data = planner._extract_json_array(text)
        self.assertEqual(len(data), 1)

    def test_markdown_fence_no_language(self) -> None:
        text = "```\n" + json.dumps([_valid_item()]) + "\n```"
        data = planner._extract_json_array(text)
        self.assertEqual(len(data), 1)

    def test_conversational_filler_surrounding_array(self) -> None:
        text = (
            "Ось твої сценарії, друже:\n"
            + json.dumps([_valid_item()])
            + "\nСподіваюсь, сподобається!"
        )
        data = planner._extract_json_array(text)
        self.assertEqual(len(data), 1)

    def test_no_array_raises(self) -> None:
        with self.assertRaises(planner.PlannerValidationError):
            planner._extract_json_array("Немає жодного JSON тут.")

    def test_malformed_json_raises(self) -> None:
        with self.assertRaises(planner.PlannerValidationError):
            planner._extract_json_array("[{not valid json]")


class SanitizationTests(unittest.TestCase):
    """Truncation, loop-tag fallback, and numeric coercion."""

    def test_truncate_long_hook(self) -> None:
        long_hook = "А" * 60
        result = planner._truncate(long_hook, planner.HOOK_MAX_CHARS)
        self.assertLessEqual(len(result), planner.HOOK_MAX_CHARS)
        self.assertTrue(result.endswith("…"))

    def test_truncate_at_word_boundary(self) -> None:
        text = "слово " * 30
        result = planner._truncate(text, planner.HOOK_MAX_CHARS)
        self.assertLessEqual(len(result), planner.HOOK_MAX_CHARS)
        self.assertTrue(result.endswith("…"))

    def test_short_text_unchanged(self) -> None:
        text = "короткий хук"
        self.assertEqual(planner._truncate(text, planner.HOOK_MAX_CHARS), text)

    def test_invalid_loop_tag_falls_back(self) -> None:
        item = _valid_item(loop="hallucinated_file.mp4")
        scenario = planner._sanitize_scenario(item)
        self.assertIsNotNone(scenario)
        self.assertEqual(scenario["loop_tag"], planner.DEFAULT_LOOP_TAG)

    def test_fps_values_clamped(self) -> None:
        item = _valid_item(fps_start=999, fps_end=99.0)
        scenario = planner._sanitize_scenario(item)
        self.assertIsNotNone(scenario)
        self.assertEqual(scenario["fps_start"], planner.FPS_START_MAX)
        self.assertEqual(scenario["fps_end"], planner.FPS_END_MAX)

    def test_valid_failure_mode_preserved(self) -> None:
        item = _valid_item()
        item["failure_mode"] = "jet_takeoff"
        scenario = planner._sanitize_scenario(item)
        self.assertIsNotNone(scenario)
        self.assertEqual(scenario["failure_mode"], "jet_takeoff")

    def test_invalid_failure_mode_falls_back(self) -> None:
        item = _valid_item()
        item["failure_mode"] = "not_a_real_mode"
        scenario = planner._sanitize_scenario(item)
        self.assertIsNotNone(scenario)
        self.assertEqual(scenario["failure_mode"], config.DEFAULT_FAILURE_MODE)

    def test_missing_failure_mode_defaults(self) -> None:
        item = _valid_item()
        scenario = planner._sanitize_scenario(item)
        self.assertIsNotNone(scenario)
        self.assertEqual(scenario["failure_mode"], config.DEFAULT_FAILURE_MODE)

    def test_missing_text_fields_dropped(self) -> None:
        raw = [{"hook_text": "", "spec_text": "x", "loop_tag": "panic_sweat.mp4"}]
        with self.assertRaises(planner.PlannerValidationError):
            planner._sanitize_scenarios(raw)

    def test_zero_valid_items_raises(self) -> None:
        raw = ["not a dict", {"hook_text": "", "spec_text": ""}]
        with self.assertRaises(planner.PlannerValidationError):
            planner._sanitize_scenarios(raw)


class ApiClientTests(unittest.TestCase):
    """Retry, fallback, and error handling for the OpenRouter client."""

    def setUp(self) -> None:
        patcher = patch("src.planner._discover_free_text_models", return_value=())
        self.mock_discover = patcher.start()
        self.addCleanup(patcher.stop)

    @patch("src.planner.time.sleep")
    @patch("src.planner.requests.post")
    def test_429_fails_over_to_next_model_immediately(self, mock_post, mock_sleep) -> None:
        mock_post.side_effect = [
            _FakeResponse(429, "rate limited"),
            _FakeResponse(200, json_body=_envelope(json.dumps([_valid_item()]))),
        ]
        data = planner._request_scenarios(1, "test-key")
        self.assertEqual(len(data), 1)
        # A single 429 must switch models immediately, not retry 3x.
        self.assertEqual(mock_post.call_count, 2)
        first_model = mock_post.call_args_list[0].kwargs["json"]["model"]
        second_model = mock_post.call_args_list[1].kwargs["json"]["model"]
        self.assertEqual(first_model, planner.config.MODEL_CANDIDATES[0])
        self.assertEqual(second_model, planner.config.MODEL_CANDIDATES[1])

    @patch("src.planner.time.sleep")
    @patch("src.planner.requests.post")
    def test_daily_quota_429_raises_rate_limit_error(self, mock_post, mock_sleep) -> None:
        body = json.dumps({"error": {"message": "free-models-per-day limit reached"}})
        mock_post.return_value = _FakeResponse(429, body)
        with self.assertRaises(planner.PlannerRateLimitError):
            planner._request_scenarios(1, "test-key")
        # Daily quota must fail fast with no useless retries or failover.
        self.assertEqual(mock_post.call_count, 1)

    @patch("src.planner.time.sleep")
    @patch("src.planner.requests.post")
    def test_exhaustion_raises_planner_error(self, mock_post, mock_sleep) -> None:
        mock_post.return_value = _FakeResponse(429, "rate limited")
        with self.assertRaises(planner.PlannerError):
            planner._request_scenarios(1, "test-key")
        # One attempt per model (3 models), no 3x retry on a throttled model.
        self.assertEqual(mock_post.call_count, 3)

    @patch("src.planner.requests.post")
    def test_malformed_json_raises_validation_error(self, mock_post) -> None:
        response = _FakeResponse(200, "це взагалі не JSON")
        with self.assertRaises(planner.PlannerValidationError):
            planner._extract_content_from_envelope(response)

    @patch("src.planner.requests.post")
    def test_missing_choices_raises_validation_error(self, mock_post) -> None:
        response = _FakeResponse(200, json_body={"choices": []})
        with self.assertRaises(planner.PlannerValidationError):
            planner._extract_content_from_envelope(response)

    @patch("src.planner.requests.post")
    def test_empty_content_raises_validation_error(self, mock_post) -> None:
        response = _FakeResponse(200, json_body=_envelope("   "))
        with self.assertRaises(planner.PlannerValidationError):
            planner._extract_content_from_envelope(response)

    @patch("src.planner.requests.post")
    def test_reasoning_field_fallback(self, mock_post) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning": json.dumps([_valid_item()]),
                    }
                }
            ]
        }
        response = _FakeResponse(200, json_body=body)
        content = planner._extract_content_from_envelope(response)
        self.assertEqual(content, json.dumps([_valid_item()]))

    @patch("src.planner.time.sleep")
    @patch("src.planner.requests.post")
    def test_malformed_content_falls_through_to_next_model(self, mock_post, mock_sleep) -> None:
        mock_post.return_value = _FakeResponse(200, "це взагалі не JSON")
        with self.assertRaises(planner.PlannerError):
            planner._request_scenarios(1, "test-key")
        # One attempt per model (3 models), no retries on malformed content.
        self.assertEqual(mock_post.call_count, 3)

    @patch("src.planner.requests.post")
    def test_401_raises_configuration_error(self, mock_post) -> None:
        mock_post.return_value = _FakeResponse(401, "unauthorized")
        with self.assertRaises(planner.PlannerConfigurationError):
            planner._request_scenarios(1, "test-key")


class ApiKeyTests(unittest.TestCase):
    """API key validation."""

    @patch("src.planner.config.get_api_key", return_value=None)
    def test_missing_key_raises(self, mock_get) -> None:
        with self.assertRaises(planner.PlannerConfigurationError):
            planner._get_api_key()

    @patch("src.planner.config.get_api_key", return_value="your_api_key_here")
    def test_placeholder_key_raises(self, mock_get) -> None:
        with self.assertRaises(planner.PlannerConfigurationError):
            planner._get_api_key()

    @patch("src.planner.config.get_api_key", return_value="sk-or-v1-real-key")
    def test_valid_key_returned(self, mock_get) -> None:
        self.assertEqual(planner._get_api_key(), "sk-or-v1-real-key")


class ModelDiscoveryTests(unittest.TestCase):
    """Dynamic free-model discovery and candidate ordering."""

    def setUp(self) -> None:
        planner._discovery_cache = None
        planner._discovery_cache_ts = 0.0

    @patch("src.planner._discover_free_text_models", return_value=("discovered/model:free",))
    def test_build_candidate_models_puts_openrouter_free_first(self, mock_discover) -> None:
        candidates = planner._build_candidate_models("test-key")
        self.assertEqual(candidates[0], "openrouter/free")
        self.assertIn("discovered/model:free", candidates)
        # Discovered models are merged before the static fallbacks.
        self.assertLess(
            candidates.index("discovered/model:free"),
            candidates.index("google/gemma-4-26b-a4b-it:free"),
        )

    @patch("src.planner.requests.get")
    def test_discover_free_text_models_filters(self, mock_get) -> None:
        mock_get.return_value.raise_for_status.return_value = None
        mock_get.return_value.json.return_value = {
            "data": [
                {
                    "id": "google/gemma-4-26b-a4b-it:free",
                    "name": "Gemma 4",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "meta-llama/llama-3.3-70b-instruct:free",
                    "name": "Llama 3.3",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "openai/embedding-3:free",
                    "name": "Embedding",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "some/audio-tts:free",
                    "name": "Audio TTS",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "some/rerank:free",
                    "name": "Rerank",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
                {
                    "id": "paid/model:free",
                    "name": "Paid",
                    "pricing": {"prompt": "0.5", "completion": "0.5"},
                },
                {
                    "id": "paid/model2",
                    "name": "Not free suffix",
                    "pricing": {"prompt": "0", "completion": "0"},
                },
            ]
        }

        result = planner._discover_free_text_models("test-key")

        self.assertEqual(
            result,
            (
                "google/gemma-4-26b-a4b-it:free",
                "meta-llama/llama-3.3-70b-instruct:free",
            ),
        )

    @patch("src.planner.requests.get")
    def test_discover_returns_empty_on_error(self, mock_get) -> None:
        mock_get.side_effect = requests.exceptions.RequestException("boom")
        self.assertEqual(planner._discover_free_text_models("test-key"), ())


class UkrainianQualityGateTests(unittest.TestCase):
    """Rejection of Russian letters and non-Cyrillic text."""

    def test_rejects_russian_letter_in_hook(self) -> None:
        item = _valid_item(hook="GTA 6 НА СЛАБКОМУ НОУТІ — это жёстко")
        self.assertIsNone(planner._sanitize_scenario(item))

    def test_rejects_russian_letter_in_spec(self) -> None:
        item = _valid_item(spec="Intel Celeron, 4 ГБ RAM, это жёстко")
        self.assertIsNone(planner._sanitize_scenario(item))

    def test_rejects_non_cyrillic_text(self) -> None:
        item = _valid_item(
            hook="GTA 6 ON A POTATO PC",
            spec="Intel Celeron 4GB RAM",
        )
        self.assertIsNone(planner._sanitize_scenario(item))

    def test_accepts_clean_ukrainian(self) -> None:
        self.assertIsNotNone(planner._sanitize_scenario(_valid_item()))


class OfflineFallbackTests(unittest.TestCase):
    """Zero-downtime fallback to the curated offline scenario bank."""

    def _assert_offline_scenarios_inserted(self, mock_insert) -> None:
        mock_insert.assert_called_once()
        scenarios = mock_insert.call_args[0][0]
        offline_hooks = {s["hook_text"] for s in planner.OFFLINE_FALLBACK_SCENARIOS}
        for scenario in scenarios:
            self.assertIn(scenario["hook_text"], offline_hooks)

    @patch("src.planner.database.insert_scenarios", return_value=2)
    @patch("src.planner.database.get_existing_hook_texts", return_value=set())
    @patch(
        "src.planner._request_scenarios",
        side_effect=planner.PlannerRateLimitError(
            retry_after=3600.0, scope=planner.RateLimitScope.DAILY_QUOTA
        ),
    )
    @patch("src.planner._get_api_key", return_value="test-key")
    @patch("src.planner.database.count_planned_items", return_value=0)
    @patch("src.planner.database.init_db")
    def test_falls_back_on_rate_limit_error(
        self, mock_init, mock_count, mock_key, mock_request, mock_existing, mock_insert
    ) -> None:
        result = planner.ensure_content_plan(batch_size=2, force=True)
        self.assertEqual(result, 2)
        self._assert_offline_scenarios_inserted(mock_insert)

    @patch("src.planner.database.insert_scenarios", return_value=2)
    @patch("src.planner.database.get_existing_hook_texts", return_value=set())
    @patch(
        "src.planner._request_scenarios",
        side_effect=planner.PlannerError("network down"),
    )
    @patch("src.planner._get_api_key", return_value="test-key")
    @patch("src.planner.database.count_planned_items", return_value=0)
    @patch("src.planner.database.init_db")
    def test_falls_back_on_network_error(
        self, mock_init, mock_count, mock_key, mock_request, mock_existing, mock_insert
    ) -> None:
        result = planner.ensure_content_plan(batch_size=2, force=True)
        self.assertEqual(result, 2)
        self._assert_offline_scenarios_inserted(mock_insert)

    @patch("src.planner.database.insert_scenarios", return_value=2)
    @patch("src.planner.database.get_existing_hook_texts", return_value=set())
    @patch(
        "src.planner._get_api_key",
        side_effect=planner.PlannerConfigurationError("missing key"),
    )
    @patch("src.planner.database.count_planned_items", return_value=0)
    @patch("src.planner.database.init_db")
    def test_falls_back_on_missing_key(
        self, mock_init, mock_count, mock_key, mock_existing, mock_insert
    ) -> None:
        result = planner.ensure_content_plan(batch_size=2, force=True)
        self.assertEqual(result, 2)
        self._assert_offline_scenarios_inserted(mock_insert)

    @patch("src.planner.database.insert_scenarios")
    @patch("src.planner.database.get_existing_hook_texts", return_value=set())
    @patch(
        "src.planner._request_scenarios",
        side_effect=planner.PlannerRateLimitError(
            retry_after=3600.0, scope=planner.RateLimitScope.DAILY_QUOTA
        ),
    )
    @patch("src.planner._get_api_key", return_value="test-key")
    @patch("src.planner.database.count_planned_items", return_value=0)
    @patch("src.planner.database.init_db")
    def test_still_raises_when_allow_fallback_false(
        self, mock_init, mock_count, mock_key, mock_request, mock_existing, mock_insert
    ) -> None:
        with self.assertRaises(planner.PlannerError):
            planner.ensure_content_plan(batch_size=2, force=True, allow_fallback=False)
        mock_insert.assert_not_called()


def _verdict(
    index: int,
    humor: float = 9.0,
    ukrainian: float = 9.0,
    contrast: float = 9.0,
    feedback: str = "чудово",
) -> critic.CriticVerdict:
    """Build a single critic verdict with explicit scores."""
    return critic.CriticVerdict(
        index=index,
        humor_score=humor,
        ukrainian_score=ukrainian,
        contrast_score=contrast,
        feedback=feedback,
    )


class SelfCorrectionTests(unittest.TestCase):
    """Bounded Best-of-N self-correction loop in ``_apply_critic_quality_gate``."""

    def _scenarios(self, count: int = 2) -> list[dict]:
        return [
            {
                "hook_text": f"GTA 6 НА СЛАБКОМУ НОУТІ {i}",
                "spec_text": "Intel Celeron, 4 ГБ RAM",
                "loop_tag": "panic_sweat.mp4",
                "fps_start": 60,
                "fps_end": 0.4,
            }
            for i in range(count)
        ]

    @patch("src.planner._revise_rejected_scenarios")
    @patch("src.critic.evaluate_scenarios_batch")
    def test_rejected_scenario_triggers_revision_with_feedback(
        self, mock_critic, mock_revise
    ) -> None:
        scenarios = self._scenarios(2)
        # First evaluation: slot 0 passes, slot 1 fails.
        mock_critic.side_effect = [
            [_verdict(0), _verdict(1, humor=5.0, ukrainian=5.0, contrast=5.0, feedback="занадто генерично")],
            [_verdict(0, feedback="виправлено")],
        ]
        revised = {
            "hook_text": "GTA 6 НА СЛАБКОМУ НОУТІ 1 (виправлено)",
            "spec_text": "Intel Celeron, 4 ГБ RAM, вогнегасник",
            "loop_tag": "panic_sweat.mp4",
            "fps_start": 60,
            "fps_end": 0.4,
        }
        mock_revise.return_value = [revised]

        result = planner._apply_critic_quality_gate(scenarios, "gen-model", "key")

        # Revision was called once with the rejected scenario + its feedback.
        mock_revise.assert_called_once()
        rejected_arg = mock_revise.call_args[0][0]
        feedback_arg = mock_revise.call_args[0][1]
        self.assertEqual(len(rejected_arg), 1)
        self.assertEqual(rejected_arg[0]["hook_text"], "GTA 6 НА СЛАБКОМУ НОУТІ 1")
        self.assertEqual(feedback_arg, ["занадто генерично"])

        # Slot 1 was revised and its revision_count incremented.
        self.assertEqual(result[1]["revision_count"], 1)
        self.assertEqual(result[1]["hook_text"], "GTA 6 НА СЛАБКОМУ НОУТІ 1 (виправлено)")
        self.assertEqual(result[0]["revision_count"], 0)
        # All scenarios carry critic metadata.
        for scenario in result:
            self.assertIn("critic_score", scenario)
            self.assertIn("critic_feedback", scenario)
            self.assertEqual(scenario["generator_model"], "gen-model")

    @patch("src.planner._revise_rejected_scenarios")
    @patch("src.critic.evaluate_scenarios_batch")
    def test_stops_at_max_revision_rounds(self, mock_critic, mock_revise) -> None:
        scenarios = self._scenarios(1)
        # Always fail, so every round triggers a revision.
        mock_critic.return_value = [
            _verdict(0, humor=5.0, ukrainian=5.0, contrast=5.0, feedback="погано")
        ]
        mock_revise.return_value = [self._scenarios(1)[0]]

        with patch.object(planner.config, "CRITIC_MAX_REVISION_ROUNDS", 2):
            result = planner._apply_critic_quality_gate(scenarios, "gen", "key")

        self.assertEqual(mock_revise.call_count, 2)
        self.assertEqual(result[0]["revision_count"], 2)

    @patch("src.planner._revise_rejected_scenarios")
    @patch("src.critic.evaluate_scenarios_batch")
    def test_keeps_best_of_n_candidate(self, mock_critic, mock_revise) -> None:
        scenarios = self._scenarios(1)
        # First: fail (5.0). Revision returns a better scenario; second: pass (8.0).
        mock_critic.side_effect = [
            [_verdict(0, humor=5.0, ukrainian=5.0, contrast=5.0, feedback="погано")],
            [_verdict(0, humor=8.0, ukrainian=8.0, contrast=8.0, feedback="краще")],
        ]
        better = {
            "hook_text": "GTA 6 НА СЛАБКОМУ НОУТІ (краще)",
            "spec_text": "Intel Celeron, 4 ГБ RAM, вогнегасник",
            "loop_tag": "panic_sweat.mp4",
            "fps_start": 60,
            "fps_end": 0.4,
        }
        mock_revise.return_value = [better]

        result = planner._apply_critic_quality_gate(scenarios, "gen", "key")

        self.assertEqual(result[0]["hook_text"], "GTA 6 НА СЛАБКОМУ НОУТІ (краще)")
        self.assertEqual(result[0]["critic_score"], 8.0)
        self.assertEqual(result[0]["revision_count"], 1)

    @patch("src.planner._revise_rejected_scenarios")
    @patch("src.critic.evaluate_scenarios_batch")
    def test_keeps_original_when_revision_not_better(self, mock_critic, mock_revise) -> None:
        scenarios = self._scenarios(1)
        # First: fail (5.0). Revision returns a worse scenario; second: fail (4.0).
        mock_critic.side_effect = [
            [_verdict(0, humor=5.0, ukrainian=5.0, contrast=5.0, feedback="погано")],
            [_verdict(0, humor=4.0, ukrainian=4.0, contrast=4.0, feedback="ще гірше")],
        ]
        mock_revise.return_value = [self._scenarios(1)[0]]

        with patch.object(planner.config, "CRITIC_MAX_REVISION_ROUNDS", 1):
            result = planner._apply_critic_quality_gate(scenarios, "gen", "key")

        # Original kept because the revision scored lower.
        self.assertEqual(result[0]["hook_text"], "GTA 6 НА СЛАБКОМУ НОУТІ 0")
        self.assertEqual(result[0]["critic_score"], 5.0)
        self.assertEqual(result[0]["revision_count"], 1)


class FewShotBlockTests(unittest.TestCase):
    """Few-shot prompt injection from top-performing scenarios."""

    def test_returns_empty_when_no_rows(self) -> None:
        with patch("src.planner.database.get_top_performing_published", return_value=[]):
            self.assertEqual(planner._build_few_shot_block(), "")

    def test_returns_empty_on_database_error(self) -> None:
        with patch(
            "src.planner.database.get_top_performing_published",
            side_effect=RuntimeError("db down"),
        ):
            self.assertEqual(planner._build_few_shot_block(), "")

    def test_formats_top_rows_as_json(self) -> None:
        rows = [
            {
                "hook_text": "GTA 6 НА ОФІСНОМУ НОУТІ",
                "spec_text": "spec",
                "failure_mode": "jet_takeoff",
                "loop_tag": "panic_sweat.mp4",
                "views": 100,
                "likes": 10,
                "engagement_score": 12.5,
            }
        ]
        with patch("src.planner.database.get_top_performing_published", return_value=rows):
            block = planner._build_few_shot_block()
        self.assertIn("GTA 6 НА ОФІСНОМУ НОУТІ", block)
        self.assertIn("jet_takeoff", block)
        self.assertIn("НЕ копіюй", block)

    def test_injects_into_messages(self) -> None:
        rows = [
            {
                "hook_text": "hook",
                "spec_text": "spec",
                "failure_mode": "jet_takeoff",
                "loop_tag": "panic_sweat.mp4",
                "views": 1,
                "likes": 0,
                "engagement_score": 0.0,
            }
        ]
        with patch("src.planner.database.get_top_performing_published", return_value=rows):
            messages = planner._build_messages(2)
        user_content = messages[1]["content"]
        self.assertIn("Найуспішніші сценарії", user_content)


if __name__ == "__main__":
    unittest.main()
