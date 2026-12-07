"""Unit tests for the Multi-Agent Quality Control critic (``src.critic``)."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from src import critic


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


def _scenario(
    hook: str = "GTA 6 НА СЛАБКОМУ НОУТІ",
    spec: str = "Intel Celeron, 4 ГБ RAM, вентилятор як турбіна",
) -> dict:
    return {
        "hook_text": hook,
        "spec_text": spec,
        "loop_tag": "panic_sweat.mp4",
        "fps_start": 60,
        "fps_end": 0.4,
    }


class CriticVerdictTests(unittest.TestCase):
    """Weighted score calculation and pass/fail thresholds."""

    def test_weighted_score_rounds_to_one_decimal(self) -> None:
        verdict = critic.CriticVerdict(
            index=0,
            humor_score=8.0,
            ukrainian_score=9.0,
            contrast_score=7.0,
            feedback="",
        )
        # 0.4*8 + 0.3*9 + 0.3*7 = 3.2 + 2.7 + 2.1 = 8.0
        self.assertEqual(verdict.total_score, 8.0)
        self.assertTrue(verdict.passed)

    def test_fails_when_ukrainian_below_six(self) -> None:
        verdict = critic.CriticVerdict(
            index=0,
            humor_score=9.0,
            ukrainian_score=5.0,
            contrast_score=9.0,
            feedback="",
        )
        # total = 0.4*9 + 0.3*5 + 0.3*9 = 3.6 + 1.5 + 2.7 = 7.8 (>= 7.0)
        self.assertGreaterEqual(verdict.total_score, 7.0)
        self.assertFalse(verdict.passed)

    def test_fails_when_total_below_threshold(self) -> None:
        verdict = critic.CriticVerdict(
            index=0,
            humor_score=5.0,
            ukrainian_score=8.0,
            contrast_score=5.0,
            feedback="",
        )
        # total = 0.4*5 + 0.3*8 + 0.3*5 = 2.0 + 2.4 + 1.5 = 5.9
        self.assertLess(verdict.total_score, 7.0)
        self.assertFalse(verdict.passed)


class VerdictParsingTests(unittest.TestCase):
    """Lenient JSON verdict parsing and alignment."""

    def test_parse_verdicts_clamps_scores(self) -> None:
        data = [
            {
                "index": 0,
                "humor_score": 99,
                "ukrainian_score": -5,
                "contrast_score": "8.5",
                "feedback": "ок",
            }
        ]
        verdicts = critic._parse_verdicts(data)
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0].humor_score, 10.0)
        self.assertEqual(verdicts[0].ukrainian_score, 1.0)
        self.assertEqual(verdicts[0].contrast_score, 8.5)

    def test_align_verdicts_fills_missing_with_offline(self) -> None:
        scenarios = [_scenario(), _scenario(), _scenario()]
        data = [
            {
                "index": 0,
                "humor_score": 9.0,
                "ukrainian_score": 9.0,
                "contrast_score": 9.0,
                "feedback": "чудово",
            }
        ]
        verdicts = critic._align_verdicts(data, scenarios)
        self.assertEqual(len(verdicts), 3)
        self.assertEqual(verdicts[0].index, 0)
        # Missing slots are scored via the offline heuristic.
        self.assertIsInstance(verdicts[1], critic.CriticVerdict)
        self.assertIsInstance(verdicts[2], critic.CriticVerdict)


class CrossModelSelectionTests(unittest.TestCase):
    """Anti-bias critic model selection."""

    @patch("src.critic._build_candidate_models", return_value=("gen", "other1", "other2"))
    def test_exclude_model_moved_to_end(self, mock_candidates) -> None:
        result = critic._build_critic_models("key", exclude_model="gen")
        self.assertEqual(result, ("other1", "other2", "gen"))

    @patch("src.critic._build_candidate_models", return_value=("gen",))
    def test_single_model_used_regardless(self, mock_candidates) -> None:
        result = critic._build_critic_models("key", exclude_model="gen")
        self.assertEqual(result, ("gen",))

    @patch("src.critic._build_candidate_models", return_value=("gen", "other"))
    def test_no_exclude_keeps_order(self, mock_candidates) -> None:
        result = critic._build_critic_models("key", exclude_model=None)
        self.assertEqual(result, ("gen", "other"))


class BatchEvaluationTests(unittest.TestCase):
    """Single-call LLM batch evaluation with failover."""

    @patch("src.critic._build_candidate_models", return_value=("critic-model",))
    @patch("src.critic.requests.post")
    def test_batch_llm_evaluation_parses_verdicts(self, mock_post, mock_models) -> None:
        verdict_payload = [
            {
                "index": 0,
                "humor_score": 9.0,
                "ukrainian_score": 9.0,
                "contrast_score": 9.0,
                "feedback": "чудово",
            }
        ]
        mock_post.return_value = _FakeResponse(
            200, json_body=_envelope(json.dumps(verdict_payload))
        )
        scenarios = [_scenario()]
        verdicts = critic._evaluate_scenarios_llm(scenarios, None, "key")
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0].total_score, 9.0)

    @patch("src.critic._build_candidate_models", return_value=("critic-model",))
    @patch("src.critic.requests.post")
    def test_batch_llm_extracts_reasoning_field(self, mock_post, mock_models) -> None:
        verdict_payload = [
            {
                "index": 0,
                "humor_score": 8.0,
                "ukrainian_score": 8.0,
                "contrast_score": 8.0,
                "feedback": "норм",
            }
        ]
        body = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning": json.dumps(verdict_payload),
                    }
                }
            ]
        }
        mock_post.return_value = _FakeResponse(200, json_body=body)
        verdicts = critic._evaluate_scenarios_llm([_scenario()], None, "key")
        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0].total_score, 8.0)


class OfflineFallbackTests(unittest.TestCase):
    """Deterministic offline heuristic judge and seamless fallback."""

    def test_offline_scores_are_realistic(self) -> None:
        scenarios = [_scenario()]
        verdicts = critic.evaluate_scenarios_offline(scenarios)
        self.assertEqual(len(verdicts), 1)
        self.assertGreaterEqual(verdicts[0].total_score, 7.0)
        self.assertLessEqual(verdicts[0].total_score, 9.2)

    def test_offline_penalizes_russian_letters(self) -> None:
        scenarios = [_scenario(hook="GTA 6 НА СЛАБКОМ НОУТІ ы")]
        verdicts = critic.evaluate_scenarios_offline(scenarios)
        self.assertLess(verdicts[0].ukrainian_score, 6.0)
        self.assertFalse(verdicts[0].passed)

    def test_offline_flags_failure_mode_mismatch(self) -> None:
        scenario = _scenario(spec="Перегрів GPU, ноутбук плавиться")
        scenario["failure_mode"] = "bsod_crash"
        verdicts = critic.evaluate_scenarios_offline([scenario])
        self.assertIn("Невідповідність failure_mode", verdicts[0].feedback)

    def test_offline_accepts_matching_failure_mode(self) -> None:
        scenario = _scenario(spec="Перегрів GPU, ноутбук плавиться")
        scenario["failure_mode"] = "thermal_meltdown"
        verdicts = critic.evaluate_scenarios_offline([scenario])
        self.assertNotIn("Невідповідність failure_mode", verdicts[0].feedback)

    @patch("src.critic._get_api_key_safe", return_value=None)
    def test_batch_falls_back_offline_when_no_key(self, mock_key) -> None:
        scenarios = [_scenario()]
        verdicts = critic.evaluate_scenarios_batch(scenarios)
        self.assertEqual(len(verdicts), 1)
        self.assertIsInstance(verdicts[0], critic.CriticVerdict)

    @patch("src.critic._get_api_key_safe", return_value="key")
    @patch("src.critic._evaluate_scenarios_llm", side_effect=critic.PlannerError("boom"))
    def test_batch_falls_back_offline_on_error(self, mock_llm, mock_key) -> None:
        scenarios = [_scenario()]
        verdicts = critic.evaluate_scenarios_batch(scenarios)
        self.assertEqual(len(verdicts), 1)
        self.assertIsInstance(verdicts[0], critic.CriticVerdict)


if __name__ == "__main__":
    unittest.main()
