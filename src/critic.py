"""Multi-Agent Quality Control — ``LLM-as-a-Judge`` with bounded self-correction.

This module implements a deterministic, token-efficient, cross-model Critic
Agent that scores generated TikTok scenarios before they enter the render
queue. It reuses the adaptive rate limiter and failover router from
:mod:`src.rate_limiter` and the lenient JSON parsing helpers from
:mod:`src.planner`.

Two evaluation strategies are provided:

* :func:`evaluate_scenarios_batch` — a single OpenRouter call that scores an
  entire batch at once (conserving ``:free`` rate limits), preferring a
  *different* model than the generator to reduce self-bias.
* :func:`evaluate_scenarios_offline` — a deterministic heuristic judge used
  when the API key is missing, offline mode is active, or every model fails,
  so ``critic_score`` is always populated.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from . import config
from .exceptions import (
    PlannerConfigurationError,
    PlannerError,
    PlannerValidationError,
)
from .planner import (
    _PLACEHOLDER_VALUES,
    _build_candidate_models,
    _build_headers,
    _extract_content_from_envelope,
    _extract_json_array,
    _has_cyrillic,
    _has_russian_letters,
    _record_telemetry,
)
from .rate_limiter import (
    ModelFailoverRouter,
    PlannerRateLimitError,
    RateLimitScope,
    SlidingWindowPacer,
    parse_rate_limit_info,
)

logger = logging.getLogger(__name__)

# --- Request tuning ---------------------------------------------------------
REQUEST_TIMEOUT: float = 45.0

# --- Offline heuristic keyword signals --------------------------------------
_HARDWARE_TERMS: tuple[str, ...] = (
    "gt 710",
    "gt710",
    "celeron",
    "pentium",
    "atom",
    "ddr",
    "4 гб",
    "2 гб",
    "вбудована",
    "інтегрована",
    "офісний",
    "ноут",
    "слабк",
    "потужн",
    "відеопам",
)
_COOLING_TERMS: tuple[str, ...] = (
    "пельмен",
    "вогнегасник",
    "холодильник",
    "балкон",
    "хом'як",
    "хомяк",
    "горошок",
    "лід",
    "льод",
    "свята вода",
    "свічка",
    "вентилятор",
    "турбіна",
    "гриль",
    "сковорід",
    "радіатор",
)
_CRASH_TERMS: tuple[str, ...] = (
    "синій екран",
    "bsod",
    "завис",
    "застиг",
    "слайдшоу",
    "fps",
    "кадр",
    "лаг",
)

# Keyword signals mapping each failure mode to the text that should trigger it.
_FAILURE_MODE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "thermal_meltdown": (
        "перегрів", "плав", "гриль", "пельмен", "лід", "льод",
        "вогнегасник", "температур", "горить", "гаряч", "сковорід",
    ),
    "bsod_crash": (
        "синій екран", "bsod", "завис", "застиг", "крах", "драйвер",
        "впала", "впав", "систем",
    ),
    "powerpoint_slideshow": (
        "слайдшоу", "fps", "лаг", "кадр", "повільн", "стоп-кадр",
    ),
    "jet_takeoff": (
        "вентилятор", "турбін", "кулер", "зліта", "реве", "шум", "злетів",
    ),
    "vram_artifact_hell": (
        "артефакт", "відеопам", "відеокарт", "кольор", "психодел", "глюк",
    ),
}


 # Keyword signals mapping each loop asset to the text that should trigger it,
# used to flag semantic mismatches between the joke and its chosen ``loop_tag``.
_LOOP_TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "panic_sweat.mp4": ("панік", "піт", "спітн", "страх", "мокр"),
    "freeze_stare.mp4": ("завис", "застиг", "погляд", "стоп-кадр", "чека"),
    "laptop_fire.mp4": ("горить", "гриль", "перегрів", "полум", "вогн"),
    "praying_gamer.mp4": ("мол", "свята вода", "свічк", "бог", "диво"),
    "face_melt.mp4": ("обличч", "плавит", "стіка", "тане"),
    "victory_2fps.mp4": ("перемог", "виграв", "легенд", "пройшов"),
    "blinding_laptop_glow.mp4": ("сліп", "блум", "флешбенг", "світ", "hdr", "вигор"),
    "burning_pc_tower.mp4": ("системн", "вежа", "блок", "пала", "корпус"),
    "gpu_lava_melt.mp4": ("лава", "gpu", "відеокарт", "плавит", "стіка"),
    "hazmat_cooling.mp4": ("хімзахист", "радіац", "токсич", "костюм", "небезпеч"),
    "jet_engine_laptop.mp4": ("реактивн", "турбін", "зліта", "літак", "двигун"),
    "smoke_ceiling.mp4": ("дим", "стел", "пожежн", "сигналізац", "задим"),
    "sparks_repair.mp4": ("іскр", "замикан", "паян", "коротк", "ремонт"),
}


def _detect_loop_tag(text: str) -> str | None:
    """Return the loop tag whose keywords best match ``text``, or ``None``."""
    best_tag: str | None = None
    best_hits: int = 0
    for tag, keywords in _LOOP_TAG_KEYWORDS.items():
        hits: int = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_tag = tag
    return best_tag if best_hits > 0 else None


def _detect_failure_mode(text: str) -> str | None:
    """Return the failure mode whose keywords best match ``text``, or ``None``."""
    best_mode: str | None = None
    best_hits: int = 0
    for mode, keywords in _FAILURE_MODE_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_mode = mode
    return best_mode if best_hits > 0 else None


@dataclass(frozen=True)
class CriticVerdict:
    """A single scenario's quality verdict from the Critic Agent.

    Attributes:
        index: Zero-based position of the scenario within the batch.
        humor_score: Wit / comedic timing / meme punchiness (1.0-10.0).
        ukrainian_score: Natural spoken Ukrainian, zero Russianisms (1.0-10.0).
        contrast_score: Absurd gap between "GTA 6 Ultra" expectation and
            "potato hardware/cooling" reality (1.0-10.0).
        total_score: Weighted average ``0.4*humor + 0.3*ukrainian +
            0.3*contrast``, rounded to one decimal.
        passed: ``True`` when ``total_score >= CRITIC_MIN_SCORE`` and
            ``ukrainian_score >= 6.0``.
        feedback: Concise Ukrainian critique (or brief praise).
    """

    index: int
    humor_score: float
    ukrainian_score: float
    contrast_score: float
    feedback: str
    total_score: float = field(init=False)
    passed: bool = field(init=False)

    def __post_init__(self) -> None:
        total: float = round(
            0.4 * self.humor_score
            + 0.3 * self.ukrainian_score
            + 0.3 * self.contrast_score,
            1,
        )
        object.__setattr__(self, "total_score", total)
        object.__setattr__(
            self,
            "passed",
            total >= config.CRITIC_MIN_SCORE and self.ukrainian_score >= 6.0,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clamp_score(value: Any) -> float:
    """Coerce a score to a float clamped to ``[1.0, 10.0]`` (rounded to 1 dp)."""
    try:
        number: float = float(value)
    except (TypeError, ValueError):
        number = 5.0
    return round(min(10.0, max(1.0, number)), 1)


def _get_api_key_safe() -> str | None:
    """Return a validated OpenRouter key, or ``None`` if missing/placeholder."""
    key: str | None = config.get_api_key("OPENROUTER_API_KEY")
    normalized: str = (key or "").strip()
    if normalized.lower() in _PLACEHOLDER_VALUES:
        return None
    return normalized


def _build_critic_models(api_key: str, exclude_model: str | None) -> tuple[str, ...]:
    """Order candidate critic models, preferring one different from the generator.

    When ``exclude_model`` is provided and alternatives exist, it is moved to
    the end so :class:`ModelFailoverRouter` selects a *different* healthy model
    first (anti-bias). If only one model is available, it is used regardless.
    """
    candidates: tuple[str, ...] = _build_candidate_models(api_key)
    if exclude_model and len(candidates) > 1:
        others: list[str] = [m for m in candidates if m != exclude_model]
        if others:
            return tuple(others + [exclude_model])
    return candidates


def _parse_verdicts(data: list[Any]) -> list[CriticVerdict]:
    """Parse a raw JSON array of verdict objects into :class:`CriticVerdict`."""
    verdicts: list[CriticVerdict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            index: int = int(item.get("index", len(verdicts)))
        except (TypeError, ValueError):
            index = len(verdicts)
        verdicts.append(
            CriticVerdict(
                index=index,
                humor_score=_clamp_score(item.get("humor_score")),
                ukrainian_score=_clamp_score(item.get("ukrainian_score")),
                contrast_score=_clamp_score(item.get("contrast_score")),
                feedback=str(item.get("feedback", "")).strip(),
            )
        )
    return verdicts


def _align_verdicts(
    data: list[Any], scenarios: list[dict[str, Any]]
) -> list[CriticVerdict]:
    """Align parsed verdicts to the input scenarios by ``index``.

    Any scenario missing a verdict (e.g. the LLM returned fewer entries) is
    scored via the offline heuristic so the result always has one verdict per
    scenario, in order.
    """
    parsed: list[CriticVerdict] = _parse_verdicts(data)
    by_index: dict[int, CriticVerdict] = {v.index: v for v in parsed}
    result: list[CriticVerdict] = []
    for i, scenario in enumerate(scenarios):
        if i in by_index:
            result.append(by_index[i])
        else:
            result.append(evaluate_scenarios_offline([scenario])[0])
    return result


# ---------------------------------------------------------------------------
# LLM batch evaluation
# ---------------------------------------------------------------------------
def _build_critic_messages(scenarios: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build the strict system + user prompts for batch scenario judging."""
    system_prompt: str = (
        "Ти — безжальний український TikTok-комедійний редактор. "
        "Твоя робота — оцінювати сатиричні сценарії про запуск GTA 6 на "
        "безнадійно слабких ноутбуках. Ти відкидаєш будь-який генеричний, "
        "клішований або несмішний жарт (оцінка нижче 7.0). "
        "Оцінюй кожен сценарій за трьома шкалами від 1.0 до 10.0: "
        "humor_score (дотепність, комедійний таймінг, мемна ударність), "
        "ukrainian_score (природна розмовна українська, нуль русизмів і "
        "кальок), contrast_score (абсурдний розрив між очікуванням "
        "\"GTA 6 Ultra\" та реальністю \"картопляного заліза/охолодження\"). "
        "Відповідай ТІЛЬКИ валідним JSON-масивом об'єктів, без markdown, "
        "без пояснень. Кожен об'єкт має містити ТІЛЬКИ ключі: index, "
        "humor_score, ukrainian_score, contrast_score, feedback. "
        "Також перевіряй, чи відповідає failure_mode тексту жарту (наприклад, "
        "жарт про перегрів не повинен мати режим bsod_crash, а жарт про синій "
        "екран — режим thermal_meltdown); якщо невідповідність — зазнач це у "
        "feedback. "
        "Перевіряй також, чи loop_tag семантично відповідає тексту жарту "
        "(наприклад, жарт про дим/пожежу не повинен мати loop_tag "
        "freeze_stare.mp4, а жарт про турбіну — loop_tag praying_gamer.mp4); "
        "якщо невідповідність — зазнач це у feedback. "
        "feedback — стисла конкретна українська критика: якщо сценарій "
        "провалився, поясни чому і яку конкретну абсурдну деталь заліза чи "
        "охолодження додати; якщо пройшов — коротка похвала."
    )

    compact: list[dict[str, Any]] = [
        {
            "index": i,
            "hook_text": scenario.get("hook_text", ""),
            "spec_text": scenario.get("spec_text", ""),
            "loop_tag": scenario.get("loop_tag", ""),
            "fps_start": scenario.get("fps_start", 60),
            "fps_end": scenario.get("fps_end", 0.4),
            "failure_mode": scenario.get("failure_mode", config.DEFAULT_FAILURE_MODE),
        }
        for i, scenario in enumerate(scenarios)
    ]

    user_prompt: str = (
        "Оціни наступні сценарії. Виведи ТІЛЬКИ JSON-масив з рівно "
        f"{len(scenarios)} об'єктами у тому ж порядку (index від 0 до "
        f"{len(scenarios) - 1}).\n\n"
        + json.dumps(compact, ensure_ascii=False)
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _evaluate_scenarios_llm(
    scenarios: list[dict[str, Any]],
    exclude_model: str | None,
    api_key: str,
) -> list[CriticVerdict]:
    """Score a batch of scenarios via a single OpenRouter call with failover."""
    pacer: SlidingWindowPacer = SlidingWindowPacer(
        max_requests_per_minute=config.OPENROUTER_MAX_RPM,
        min_interval_seconds=config.OPENROUTER_MIN_INTERVAL,
    )
    router: ModelFailoverRouter = ModelFailoverRouter(
        _build_critic_models(api_key, exclude_model),
        telemetry=_record_telemetry,
        role="critic",
    )
    last_error: Exception | None = None
    tried: set[str] = set()

    while True:
        model: str = router.select_model()
        if model in tried:
            break

        pacer.acquire()
        started: float = time.monotonic()
        try:
            response = requests.post(
                config.OPENROUTER_ENDPOINT,
                headers=_build_headers(api_key),
                json={
                    "model": model,
                    "messages": _build_critic_messages(scenarios),
                    "temperature": 0.2,
                    "max_tokens": 4096,
                },
                timeout=REQUEST_TIMEOUT,
            )
        except requests.exceptions.RequestException as exc:
            last_error = exc
            tried.add(model)
            router.mark_failed(model)
            continue

        if response.status_code == 200:
            content: str = _extract_content_from_envelope(response)
            data: list[Any] = _extract_json_array(content)
            router.mark_success(model, int((time.monotonic() - started) * 1000))
            return _align_verdicts(data, scenarios)

        if response.status_code in (401, 403):
            raise PlannerConfigurationError(
                f"OpenRouter rejected credentials (HTTP {response.status_code})."
            )

        if response.status_code == 429:
            info = parse_rate_limit_info(429, response.headers, response.text)
            if info.scope == RateLimitScope.DAILY_QUOTA:
                raise PlannerRateLimitError(
                    retry_after=info.retry_after_seconds,
                    scope=info.scope,
                    message="OpenRouter daily free quota exhausted.",
                )
            router.mark_rate_limited(model, info)
            last_error = RuntimeError(f"HTTP 429: {response.text[:200]}")
            tried.add(model)
            continue

        last_error = RuntimeError(
            f"HTTP {response.status_code}: {response.text[:200]}"
        )
        tried.add(model)
        router.mark_failed(model)

    raise PlannerError(f"Critic evaluation failed: {last_error}")


def evaluate_scenarios_batch(
    scenarios: list[dict[str, Any]],
    exclude_model: str | None = None,
    api_key: str | None = None,
) -> list[CriticVerdict]:
    """Evaluate a batch of scenarios, falling back to the offline heuristic.

    Args:
        scenarios: Sanitized scenario dictionaries to score.
        exclude_model: The generator model ID to avoid for anti-bias.
        api_key: Optional explicit OpenRouter key; resolved from config when
            omitted.

    Returns:
        One :class:`CriticVerdict` per input scenario, in order. Falls back to
        :func:`evaluate_scenarios_offline` when the key is missing or every
        model fails/rate-limits, so a score is always produced.
    """
    if not scenarios:
        return []

    key: str | None = api_key if api_key is not None else _get_api_key_safe()
    if key is None:
        logger.info("No OpenRouter API key; using offline heuristic critic.")
        return evaluate_scenarios_offline(scenarios)

    try:
        return _evaluate_scenarios_llm(scenarios, exclude_model, key)
    except (PlannerError, PlannerValidationError, requests.exceptions.RequestException) as exc:
        logger.warning(
            "Critic LLM evaluation failed (%s); using offline heuristic.", exc
        )
        return evaluate_scenarios_offline(scenarios)


# ---------------------------------------------------------------------------
# Deterministic offline heuristic judge
# ---------------------------------------------------------------------------
def evaluate_scenarios_offline(
    scenarios: list[dict[str, Any]],
) -> list[CriticVerdict]:
    """Score scenarios deterministically without any network access.

    Uses concrete signals: low-end hardware / absurd cooling terms, text
    tightness, Ukrainian character purity, and the ``fps_start``/``fps_end``
    contrast ratio. Produces realistic scores (7.5-9.2 for good scenarios)
    so ``critic_score`` is always populated even offline.
    """
    verdicts: list[CriticVerdict] = []
    for i, scenario in enumerate(scenarios):
        hook: str = str(scenario.get("hook_text", ""))
        spec: str = str(scenario.get("spec_text", ""))
        combined: str = (hook + " " + spec).lower()

        # Humor: absurd hardware/cooling/crash signals + tightness bonus.
        humor: float = 7.0
        if any(term in combined for term in _COOLING_TERMS):
            humor += 1.0
        if any(term in combined for term in _HARDWARE_TERMS):
            humor += 0.5
        if any(term in combined for term in _CRASH_TERMS):
            humor += 0.3
        if 20 <= len(hook) <= 55:
            humor += 0.2
        humor = min(9.2, humor)

        # Ukrainian purity: reject Russian letters / non-Cyrillic text.
        if _has_russian_letters(hook) or _has_russian_letters(spec):
            ukrainian: float = 5.0
        elif not _has_cyrillic(hook + spec):
            ukrainian = 5.0
        else:
            ukrainian = 9.0

        # Contrast: FPS drop ratio.
        try:
            fps_start: float = float(scenario.get("fps_start", 60))
            fps_end: float = float(scenario.get("fps_end", 0.4))
        except (TypeError, ValueError):
            fps_start, fps_end = 60.0, 0.4
        ratio: float = fps_start / max(fps_end, 0.01)
        contrast: float = 7.5
        if ratio >= 50:
            contrast += 1.0
        elif ratio >= 20:
            contrast += 0.5
        contrast = min(9.2, contrast)

        feedback: str = _offline_feedback(humor, ukrainian, contrast)

        # Failure-mode coherence: flag a mismatch between the assigned visual
        # mode and the joke's actual subject (e.g. overheating joke tagged BSOD).
        failure_mode: str = str(
            scenario.get("failure_mode", config.DEFAULT_FAILURE_MODE)
        )
        detected: str | None = _detect_failure_mode(combined)
        if detected is not None and detected != failure_mode:
            feedback += (
                f" Невідповідність failure_mode: текст вказує на "
                f"'{detected}', але задано '{failure_mode}'."
            )

        # Loop-tag validity: flag a hallucinated/unknown loop file and a
        # semantic mismatch between the joke text and the chosen reaction clip.
        loop_tag: str = str(scenario.get("loop_tag", ""))
        valid_loops: tuple[str, ...] = config.discover_loop_filenames()
        if loop_tag not in valid_loops:
            feedback += (
                f" Невідомий loop_tag '{loop_tag}' — використовуй один із "
                f"дозволених файлів: {', '.join(valid_loops)}."
            )
        else:
            detected_loop: str | None = _detect_loop_tag(combined)
            if detected_loop is not None and detected_loop != loop_tag:
                feedback += (
                    f" Невідповідність loop_tag: текст вказує на "
                    f"'{detected_loop}', але задано '{loop_tag}'."
                )

        verdict = CriticVerdict(
            index=i,
            humor_score=round(humor, 1),
            ukrainian_score=round(ukrainian, 1),
            contrast_score=round(contrast, 1),
            feedback=feedback,
        )
        verdicts.append(verdict)
    return verdicts


def _offline_feedback(humor: float, ukrainian: float, contrast: float) -> str:
    """Produce a concise Ukrainian feedback string for the offline judge."""
    if ukrainian < 6.0:
        return "Текст містить русизми або не є українською — перепиши чистою мовою."
    if humor < 7.0:
        return "Жарт занадто генеричний — додай абсурдну деталь охолодження чи заліза."
    if contrast < 7.0:
        return "Слабкий контраст — підсиль розрив між GTA 6 Ultra та картопляним ПК."
    return "Чудовий сатиричний сценарій — гострий, український і абсурдний."
