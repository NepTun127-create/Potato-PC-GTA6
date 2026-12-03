"""Stage 3 — AI Content Planner (OpenRouter integration).

Generates satirical Ukrainian TikTok scenarios about running GTA 6 on
hopelessly weak laptops, validates them defensively, and persists them into
the ``content_plan`` table via :mod:`src.database`.

The module is intentionally resilient: it retries transient failures with
exponential backoff, falls back to alternative free models on rate limits,
and sanitizes loosely-formatted LLM output before it ever touches the
database.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from typing import Any

import requests

from . import config
from . import database
from . import rate_limiter
from .exceptions import (
    PlannerConfigurationError,
    PlannerError,
    PlannerValidationError,
)
from .rate_limiter import (
    ModelFailoverRouter,
    PlannerRateLimitError,
    RateLimitInfo,
    RateLimitScope,
    SlidingWindowPacer,
    parse_rate_limit_info,
)

logger = logging.getLogger(__name__)

# --- Retry / resilience constants ------------------------------------------
REQUEST_TIMEOUT: float = 45.0
MAX_ATTEMPTS: int = 3
BACKOFF_BASE_SECONDS: float = 1.0
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({500, 502, 503, 504})

# --- Validation limits ------------------------------------------------------
HOOK_MAX_CHARS: int = 55
SPEC_MAX_CHARS: int = 95
FPS_START_MIN: int = 1
FPS_START_MAX: int = 120
FPS_END_MIN: float = 0.1
FPS_END_MAX: float = 15.0
DEFAULT_LOOP_TAG: str = "panic_sweat.mp4"

# --- Placeholder API-key values that must be rejected ----------------------
_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "",
        "your_api_key_here",
        "your_api_key",
        "changeme",
        "change_me",
        "placeholder",
        "xxx",
        "sk-your-api-key",
    }
)

# --- Dynamic free-model discovery ------------------------------------------
_DISCOVERY_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "embed",
    "rerank",
    "voice",
    "audio",
    "tts",
    "whisper",
    "toolcall",
    "decider",
    "span",
    "moderation",
    "guard",
)
_DISCOVERY_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "flash",
    "lightning",
    "ultra",
    "gemma",
    "llama",
    "qwen",
    "deepseek",
)
_DISCOVERY_CACHE_TTL_SECONDS: float = 300.0

_discovery_cache: tuple[str, ...] | None = None
_discovery_cache_ts: float = 0.0

# --- Ukrainian quality gate -------------------------------------------------
_RUSSIAN_LETTERS: frozenset[str] = frozenset("ыэъёЫЭЪЁ")

# --- Curated offline fallback pool -----------------------------------------
OFFLINE_FALLBACK_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "hook_text": "GTA 6 НА НОУТІ ЗА 150$ — ЩО МОЖЕ ПІТИ НЕ ТАК?",
        "spec_text": "Intel Celeron, 4 ГБ RAM, вентилятор реве як турбіна, а FPS уже молиться",
        "loop_tag": "panic_sweat.mp4",
        "fps_start": 60,
        "fps_end": 0.4,
    },
    {
        "hook_text": "МІЙ НОУТБУК СТАВ ГРИЛЕМ ДЛЯ GTA 6",
        "spec_text": "Охолодження — пакет замороженого горошку, корпус плавиться, але гра запустилась",
        "loop_tag": "laptop_fire.mp4",
        "fps_start": 45,
        "fps_end": 1.2,
    },
    {
        "hook_text": "GTA 6 ЗАВИСЛА НА ЗАСТАВЦІ — Я ТЕЖ",
        "spec_text": "2 ГБ відеопам'яті, застиглий погляд на екран, чекаємо кадр уже п'ять хвилин",
        "loop_tag": "freeze_stare.mp4",
        "fps_start": 50,
        "fps_end": 0.3,
    },
    {
        "hook_text": "МОЛЮСЯ ЗА КОЖЕН FPS У GTA 6",
        "spec_text": "Налаштування на мінімалках, роздільна здатність 320x240, і свята вода біля ноута",
        "loop_tag": "praying_gamer.mp4",
        "fps_start": 55,
        "fps_end": 0.8,
    },
    {
        "hook_text": "ОБЛИЧЧЯ ПЛАВИТЬСЯ ВІД ЛАГІВ GTA 6",
        "spec_text": "Слайдшоу замість геймплею, 0.5 FPS, а обличчя вже стікає з екрана",
        "loop_tag": "face_melt.mp4",
        "fps_start": 48,
        "fps_end": 0.5,
    },
    {
        "hook_text": "ПЕРЕМОГА НА 2 FPS — ЦЕ ЛЕГЕНДА",
        "spec_text": "Пройшов місію за три години, кожен кадр як картина, але я переміг",
        "loop_tag": "victory_2fps.mp4",
        "fps_start": 60,
        "fps_end": 2.0,
    },
    {
        "hook_text": "GTA 6 ЗАПУСТИЛАСЬ — Я СПІТНІВ",
        "spec_text": "Офісний ноут, 4 ГБ RAM, завантаження 40 хвилин, а я вже мокрий як миша",
        "loop_tag": "panic_sweat.mp4",
        "fps_start": 52,
        "fps_end": 0.6,
    },
    {
        "hook_text": "НОУТБУК ГОРИТЬ, АЛЕ GTA 6 ЙДЕ",
        "spec_text": "Температура 105 градусів, вентилятор злетів, але головне — гра працює",
        "loop_tag": "laptop_fire.mp4",
        "fps_start": 47,
        "fps_end": 1.5,
    },
    {
        "hook_text": "ЗАСТИГЛИЙ ПОГЛЯД НА 0.3 FPS",
        "spec_text": "GTA 6 на вбудованій графіці, кадр змінюється раз на три секунди",
        "loop_tag": "freeze_stare.mp4",
        "fps_start": 50,
        "fps_end": 0.3,
    },
    {
        "hook_text": "СВЯТА ВОДА І GTA 6 НА СЛАБКОМУ ПК",
        "spec_text": "Молитва перед запуском, свічка біля ноута, і диво — гра не впала",
        "loop_tag": "praying_gamer.mp4",
        "fps_start": 58,
        "fps_end": 1.0,
    },
)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def ensure_content_plan(
    min_threshold: int = 2,
    batch_size: int = 7,
    force: bool = False,
    allow_fallback: bool = True,
) -> int:
    """Top up the content plan queue with freshly generated scenarios.

    Args:
        min_threshold: Minimum number of ``'planned'`` rows required before
            generation is skipped.
        batch_size: Number of scenarios to request from OpenRouter.
        force: If ``True``, bypass the threshold check and always generate.
        allow_fallback: If ``True`` (and ``config.ENABLE_OFFLINE_FALLBACK``),
            fall back to the curated offline scenario bank when OpenRouter is
            unavailable instead of raising.

    Returns:
        The number of newly inserted scenario rows (``0`` when skipped).

    Raises:
        PlannerConfigurationError: If the OpenRouter API key is missing and
            offline fallback is disabled.
        PlannerError: If all API attempts fail and offline fallback is
            disabled.
        PlannerValidationError: If no valid scenarios remain and offline
            fallback is disabled.
    """
    database.init_db()

    planned_count: int = database.count_planned_items()
    if not force and planned_count >= min_threshold:
        logger.info(
            "Content plan queue is sufficient (%d >= %d); skipping generation.",
            planned_count,
            min_threshold,
        )
        return 0

    use_fallback: bool = config.ENABLE_OFFLINE_FALLBACK and allow_fallback

    try:
        api_key: str = _get_api_key()
        raw_scenarios: list[Any] = _request_scenarios(batch_size, api_key)
        scenarios: list[dict[str, Any]] = _sanitize_scenarios(raw_scenarios)
    except PlannerError as exc:
        if not use_fallback:
            raise
        logger.warning(
            "OpenRouter unavailable (%s); falling back to curated offline "
            "scenario bank.",
            exc,
        )
        return _insert_offline_fallback(batch_size)

    inserted: int = database.insert_scenarios(scenarios)
    logger.info("Inserted %d new scenario(s) into content_plan.", inserted)
    return inserted


def _insert_offline_fallback(batch_size: int) -> int:
    """Insert a random sample of curated offline scenarios.

    Avoids duplicating any ``hook_text`` already present in the database
    where possible, sanitizes the sample, and persists it.
    """
    existing: set[str] = database.get_existing_hook_texts()
    available: list[dict[str, Any]] = [
        scenario
        for scenario in OFFLINE_FALLBACK_SCENARIOS
        if scenario["hook_text"] not in existing
    ]
    if not available:
        available = list(OFFLINE_FALLBACK_SCENARIOS)

    sample_size: int = min(batch_size, len(available))
    sample: list[dict[str, Any]] = random.sample(available, sample_size)
    scenarios: list[dict[str, Any]] = _sanitize_scenarios(sample)
    inserted: int = database.insert_scenarios(scenarios)
    logger.info("Inserted %d offline fallback scenario(s).", inserted)
    return inserted


# ---------------------------------------------------------------------------
# OpenRouter API client
# ---------------------------------------------------------------------------
def _get_api_key() -> str:
    """Return a validated OpenRouter API key or raise a configuration error."""
    key: str | None = config.get_api_key("OPENROUTER_API_KEY")
    normalized: str = (key or "").strip()
    if normalized.lower() in _PLACEHOLDER_VALUES:
        raise PlannerConfigurationError(
            "OPENROUTER_API_KEY is missing or still a placeholder. "
            "Set a real key in the root .env file."
        )
    return normalized


def _build_headers(api_key: str) -> dict[str, str]:
    """Build the HTTP headers required by the OpenRouter API."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/potato-pc-benchmark",
        "X-Title": "Potato PC Benchmark",
    }


def _build_payload(batch_size: int, model: str) -> dict[str, Any]:
    """Build the JSON request body for a single OpenRouter completion."""
    return {
        "model": model,
        "messages": _build_messages(batch_size),
        "temperature": 0.9,
        "max_tokens": 4096,
    }


def _backoff(attempt: int) -> float:
    """Return a jittered exponential backoff delay (seconds) for an attempt."""
    base: float = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
    return base * random.uniform(0.5, 1.5)


def _extract_content_from_envelope(response: requests.Response) -> str:
    """Extract the assistant message content from an OpenAI-style envelope.

    OpenRouter returns an OpenAI-compatible body of the form
    ``{"choices": [{"message": {"content": "..."}}]}``. Some free-tier
    models (e.g. ``nvidia/nemotron-3-ultra-550b-a55b:free``) instead emit
    ``content: null`` and place the actual text in ``message.reasoning``.
    This helper unwraps the envelope and returns the first non-empty of
    ``content`` / ``reasoning``.

    Args:
        response: A successful (HTTP 200) ``requests.Response``.

    Returns:
        The extracted text string from ``choices[0].message``.

    Raises:
        PlannerValidationError: If the body is not valid JSON, the envelope
            is malformed, or both ``content`` and ``reasoning`` are empty.
    """
    try:
        payload: Any = response.json()
    except ValueError as exc:
        raise PlannerValidationError(
            f"OpenRouter returned a non-JSON body: {exc}"
        ) from exc

    try:
        message: Any = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise PlannerValidationError(
            "OpenRouter response is missing 'choices[0].message': "
            f"{exc}"
        ) from exc

    if not isinstance(message, dict):
        raise PlannerValidationError(
            "OpenRouter 'choices[0].message' is not an object."
        )

    for field in ("content", "reasoning"):
        value: Any = message.get(field)
        if isinstance(value, str) and value.strip():
            return value

    raise PlannerValidationError(
        "OpenRouter response has no usable 'content' or 'reasoning' text."
    )


def _discover_free_text_models(api_key: str) -> tuple[str, ...]:
    """Discover healthy ``:free`` text-generation models from OpenRouter.

    Fetches the models endpoint (10s timeout) and returns a prioritized,
    deduplicated tuple of free text models. Any network/parse error returns
    ``()`` so discovery never blocks execution. Results are cached for a
    short TTL to avoid hammering the endpoint.
    """
    global _discovery_cache, _discovery_cache_ts

    now: float = time.monotonic()
    if (
        _discovery_cache is not None
        and (now - _discovery_cache_ts) < _DISCOVERY_CACHE_TTL_SECONDS
    ):
        return _discovery_cache

    try:
        response = requests.get(
            config.OPENROUTER_MODELS_ENDPOINT,
            headers=_build_headers(api_key),
            timeout=10.0,
        )
        response.raise_for_status()
        payload: Any = response.json()
    except (requests.exceptions.RequestException, ValueError):
        logger.warning("Free-model discovery failed; using static candidates.")
        _discovery_cache = ()
        _discovery_cache_ts = now
        return ()

    entries: list[Any] = payload.get("data", []) if isinstance(payload, dict) else []
    discovered: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id: Any = entry.get("id")
        if not isinstance(model_id, str) or not model_id.endswith(":free"):
            continue
        pricing: Any = entry.get("pricing")
        if not isinstance(pricing, dict):
            continue
        if pricing.get("prompt") != "0" or pricing.get("completion") != "0":
            continue
        name: str = str(entry.get("name", ""))
        combined: str = f"{model_id} {name}".lower()
        if any(keyword in combined for keyword in _DISCOVERY_EXCLUDE_KEYWORDS):
            continue
        discovered.append(model_id)

    def _priority(model_id: str) -> int:
        lowered: str = model_id.lower()
        for index, keyword in enumerate(_DISCOVERY_PRIORITY_KEYWORDS):
            if keyword in lowered:
                return index
        return len(_DISCOVERY_PRIORITY_KEYWORDS)

    discovered.sort(key=_priority)
    _discovery_cache = tuple(discovered)
    _discovery_cache_ts = now
    return _discovery_cache


def _build_candidate_models(api_key: str) -> tuple[str, ...]:
    """Build the ordered candidate model list for the failover router.

    ``openrouter/free`` is always first (native load balancer), followed by
    dynamically discovered free text models, then the static fallbacks.
    """
    discovered: tuple[str, ...] = _discover_free_text_models(api_key)
    candidates: list[str] = [config.DEFAULT_MODEL]
    seen: set[str] = {config.DEFAULT_MODEL}
    for model in (*discovered, *config.MODEL_CANDIDATES[1:]):
        if model not in seen:
            candidates.append(model)
            seen.add(model)
    return tuple(candidates)


def _request_scenarios(batch_size: int, api_key: str) -> list[Any]:
    """Request scenarios from OpenRouter with pacing and smart failover.

    Args:
        batch_size: Number of scenarios to request.
        api_key: Validated OpenRouter API key.

    Returns:
        The raw parsed JSON list from a successful response.

    Raises:
        PlannerConfigurationError: On HTTP 401/403 (bad credentials).
        PlannerRateLimitError: If the daily quota is exhausted or every model
            is cooling down beyond the wait cap.
        PlannerError: If every model/attempt is exhausted without success.
    """
    pacer: SlidingWindowPacer = SlidingWindowPacer(
        max_requests_per_minute=config.OPENROUTER_MAX_RPM,
        min_interval_seconds=config.OPENROUTER_MIN_INTERVAL,
    )
    router: ModelFailoverRouter = ModelFailoverRouter(_build_candidate_models(api_key))
    last_error: Exception | None = None
    tried: set[str] = set()

    while True:
        model: str = router.select_model()
        if model in tried:
            break

        for attempt in range(1, MAX_ATTEMPTS + 1):
            pacer.acquire()
            logger.info(
                "Requesting %d scenarios from %s (attempt %d/%d)...",
                batch_size,
                model,
                attempt,
                MAX_ATTEMPTS,
            )
            try:
                response = requests.post(
                    config.OPENROUTER_ENDPOINT,
                    headers=_build_headers(api_key),
                    json=_build_payload(batch_size, model),
                    timeout=REQUEST_TIMEOUT,
                )
            except requests.exceptions.RequestException as exc:
                last_error = exc
                logger.warning(
                    "Request to %s failed (attempt %d/%d): %s",
                    model,
                    attempt,
                    MAX_ATTEMPTS,
                    exc,
                )
                if attempt < MAX_ATTEMPTS:
                    time.sleep(_backoff(attempt))
                    continue
                break

            if response.status_code == 200:
                logger.info("Received HTTP 200 from model %s.", model)
                try:
                    content: str = _extract_content_from_envelope(response)
                    data: list[Any] = _extract_json_array(content)
                except PlannerValidationError as exc:
                    last_error = exc
                    logger.warning(
                        "Model %s returned an unusable payload: %s",
                        model,
                        exc,
                    )
                    break
                router.mark_success(model)
                return data

            if response.status_code in (401, 403):
                raise PlannerConfigurationError(
                    f"OpenRouter rejected credentials (HTTP {response.status_code})."
                )

            if response.status_code == 429:
                info: RateLimitInfo = parse_rate_limit_info(
                    429, response.headers, response.text
                )
                if info.scope == RateLimitScope.DAILY_QUOTA:
                    raise PlannerRateLimitError(
                        retry_after=info.retry_after_seconds,
                        scope=info.scope,
                        message="OpenRouter daily free quota exhausted.",
                    )
                router.mark_rate_limited(model, info)
                last_error = RuntimeError(f"HTTP 429: {response.text[:200]}")
                break

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_error = RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )
                logger.warning(
                    "Model %s returned HTTP %d (attempt %d/%d).",
                    model,
                    response.status_code,
                    attempt,
                    MAX_ATTEMPTS,
                )
                if attempt < MAX_ATTEMPTS:
                    time.sleep(_backoff(attempt))
                    continue
                break

            last_error = RuntimeError(
                f"HTTP {response.status_code}: {response.text[:200]}"
            )
            logger.error(
                "Model %s returned unexpected HTTP %d; not retrying.",
                model,
                response.status_code,
            )
            break

        # The model was either throttled (on cooldown) or exhausted its
        # attempts. Mark it as tried and apply a soft penalty so
        # ``select_model`` skips it on the next iteration.
        tried.add(model)
        router.mark_failed(model)

    raise PlannerError(f"Failed to generate scenarios: {last_error}")


# ---------------------------------------------------------------------------
# Prompt engineering
# ---------------------------------------------------------------------------
def _build_messages(batch_size: int) -> list[dict[str, str]]:
    """Build the system and user prompts for scenario generation."""
    loop_tags: str = ", ".join(config.discover_loop_filenames())

    system_prompt: str = (
        "Ти — креативний сценарист сатиричних TikTok-відео. "
        "Твоя тема: запуск GTA 6 на безнадійно слабких, офісних або "
        "перегрітих ноутбуках. Ти генеруєш короткі, вірусні, смішні "
        "сценарії українською мовою. Пиши природною, ідіоматичною "
        "українською без русизмів і машинного перекладу. Категорично "
        "заборонено використовувати російські слова та літери ы, э, ъ, ё. "
        "Відповідай ТІЛЬКИ валідним JSON-масивом об'єктів, без "
        "markdown-розмітки, без пояснень і без зайвих ключів."
    )

    user_prompt: str = f"""Згенеруй рівно {batch_size} різних, вірусних TikTok-сценаріїв про запуск GTA 6 на безнадійно слабкому ноутбуці.

Правила виводу:
1. Виведи ТІЛЬКИ сирий JSON-масив об'єктів. Без ```json, без пояснень, без зайвих ключів.
2. Кожен об'єкт має містити ТІЛЬКИ ці ключі:
   - "hook_text": ударний український хук (ціль 30–48 символів, жорсткий ліміт 55, капс або високоударний стиль).
   - "spec_text": абсурдні характеристики ПК, лайфхаки охолодження або налаштування оптимізації українською (максимум 95 символів).
   - "loop_tag": строго один із дозволених файлів: {loop_tags}.
   - "fps_start": ціле число від 45 до 60.
   - "fps_end": дробове число від 0.1 до 2.5.
3. Семантично підбирай loop_tag під сценарій:
   - panic_sweat.mp4 — паніка, піт, страх.
   - freeze_stare.mp4 — зависання, застиглий погляд.
   - laptop_fire.mp4 — ноутбук горить, перегрів.
   - praying_gamer.mp4 — геймер молиться про FPS.
   - face_melt.mp4 — обличчя плавиться від лагів.
   - victory_2fps.mp4 — перемога на 2 FPS.
4. Пиши чистою, природною українською. Заборонено російські слова, русизми,
   літери ы, э, ъ, ё та ламаний машинний переклад.

Приклади (наслідуй гумор, формат і ліміти):

[
  {{
    "hook_text": "GTA 6 НА ОФІСНОМУ НОУТІ ЗА 200$?!",
    "spec_text": "Intel Celeron, 4 ГБ RAM, вентилятор як турбіна літака, графіка на мінімалках",
    "loop_tag": "panic_sweat.mp4",
    "fps_start": 60,
    "fps_end": 0.4
  }},
  {{
    "hook_text": "МІЙ НОУТБУК ПЕРЕТВОРИВСЯ НА ГРИЛЬ",
    "spec_text": "Охолодження — пакет замороженого горошку, FPS падає швидше за температуру",
    "loop_tag": "laptop_fire.mp4",
    "fps_start": 45,
    "fps_end": 1.2
  }}
]

Тепер згенеруй {batch_size} нових унікальних сценаріїв."""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# Response sanitization & validation
# ---------------------------------------------------------------------------
def _strip_markdown_fence(text: str) -> str:
    """Remove a surrounding markdown code fence, if present."""
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines: list[str] = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_json_lenient(text: str) -> Any:
    """Parse JSON, tolerating trailing commas (a common LLM mistake)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fixed: str = re.sub(r",\s*([\]}])", r"\1", text)
        return json.loads(fixed)


def _extract_json_array(text: str) -> list[Any]:
    """Extract and parse the outermost JSON array from an LLM response.

    Args:
        text: Raw response body from the LLM.

    Returns:
        The parsed list of scenario objects.

    Raises:
        PlannerValidationError: If no JSON array is found or parsing fails.
    """
    text = _strip_markdown_fence(text)

    start: int = text.find("[")
    end: int = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise PlannerValidationError("No JSON array found in the response.")

    candidate: str = text[start : end + 1]
    try:
        data: Any = _parse_json_lenient(candidate)
    except json.JSONDecodeError as exc:
        raise PlannerValidationError(f"Response is not valid JSON: {exc}") from exc

    if not isinstance(data, list):
        raise PlannerValidationError("Expected a JSON array, got a different type.")
    return data


def _truncate(text: str, max_chars: int) -> str:
    """Truncate text to ``max_chars`` at a word boundary, appending an ellipsis."""
    if len(text) <= max_chars:
        return text
    limit: int = max_chars - 1
    truncated: str = text[:limit]
    last_space: int = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.rstrip() + "…"


def _validate_loop_tag(loop_tag: Any) -> str:
    """Validate a loop tag, falling back to a safe default on hallucination."""
    if isinstance(loop_tag, str) and loop_tag.strip() in config.discover_loop_filenames():
        return loop_tag.strip()
    logger.warning(
        "Invalid loop_tag %r; falling back to %s.",
        loop_tag,
        DEFAULT_LOOP_TAG,
    )
    return DEFAULT_LOOP_TAG


def _coerce_fps_start(value: Any) -> int:
    """Coerce and clamp ``fps_start`` to an integer within [1, 120]."""
    try:
        number: int = int(value)
    except (TypeError, ValueError):
        number = 60
    return max(FPS_START_MIN, min(FPS_START_MAX, number))


def _coerce_fps_end(value: Any) -> float:
    """Coerce and clamp ``fps_end`` to a float within [0.1, 15.0]."""
    try:
        number: float = float(value)
    except (TypeError, ValueError):
        number = 0.4
    return max(FPS_END_MIN, min(FPS_END_MAX, number))


def _has_russian_letters(text: str) -> bool:
    """Return ``True`` if ``text`` contains Russian-specific letters."""
    return any(ch in _RUSSIAN_LETTERS for ch in text)


def _has_cyrillic(text: str) -> bool:
    """Return ``True`` if ``text`` contains at least one Cyrillic character."""
    return any("\u0400" <= ch <= "\u04FF" for ch in text)


def _is_valid_ukrainian_text(text: str) -> bool:
    """Return ``True`` if ``text`` is clean, idiomatic Ukrainian.

    Rejects text containing Russian-specific letters (``ы``, ``э``, ``ъ``,
    ``ё``) or lacking any Cyrillic characters.
    """
    return (not _has_russian_letters(text)) and _has_cyrillic(text)


def _sanitize_scenario(item: Any) -> dict[str, Any] | None:
    """Validate and normalize a single scenario object.

    Returns:
        A normalized scenario dict, or ``None`` if the item is unusable.
    """
    if not isinstance(item, dict):
        return None

    hook: Any = item.get("hook_text")
    spec: Any = item.get("spec_text")
    if not isinstance(hook, str) or not hook.strip():
        return None
    if not isinstance(spec, str) or not spec.strip():
        return None

    hook = hook.strip()
    spec = spec.strip()
    if not _is_valid_ukrainian_text(hook) or not _is_valid_ukrainian_text(spec):
        logger.warning("Rejected scenario with non-Ukrainian text.")
        return None

    return {
        "hook_text": _truncate(hook, HOOK_MAX_CHARS),
        "spec_text": _truncate(spec, SPEC_MAX_CHARS),
        "loop_tag": _validate_loop_tag(item.get("loop_tag")),
        "fps_start": _coerce_fps_start(item.get("fps_start")),
        "fps_end": _coerce_fps_end(item.get("fps_end")),
    }


def _sanitize_scenarios(raw: list[Any]) -> list[dict[str, Any]]:
    """Validate a raw list of scenario objects, dropping unusable entries.

    Raises:
        PlannerValidationError: If no valid scenarios remain.
    """
    scenarios: list[dict[str, Any]] = []
    for item in raw:
        scenario: dict[str, Any] | None = _sanitize_scenario(item)
        if scenario is not None:
            scenarios.append(scenario)
    if not scenarios:
        raise PlannerValidationError("No valid scenarios remained after validation.")
    return scenarios


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="planner",
        description="Generate satirical GTA 6 scenarios via OpenRouter.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the minimum-queue threshold and always generate.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=7,
        help="Number of scenarios to generate (default: 7).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the planner as a CLI command.

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args: argparse.Namespace = _build_arg_parser().parse_args(argv)

    try:
        inserted: int = ensure_content_plan(
            batch_size=args.count,
            force=args.force,
        )
        logger.info("Planner finished. Inserted %d scenario(s).", inserted)
        return 0
    except PlannerError as exc:
        logger.error("Planner failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
