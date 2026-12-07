# 🥔 Potato PC Benchmark — Автономний AI-блогер для TikTok

Автоматизований конвеєр, який **24/7** генерує сатиричні вертикальні відео про
запуск **GTA 6** на безнадійно слабких ноутбуках — від ідеї до публікації в
TikTok без жодного ручного втручання.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-bundled-007808?logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![OpenRouter](https://img.shields.io/badge/AI-OpenRouter-8A2BE2)](https://openrouter.ai/)
[![TikTok](https://img.shields.io/badge/TikTok-API%20v2-000000?logo=tiktok&logoColor=white)](https://developers.tiktok.com/)
[![GitHub Actions](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](https://github.com/features/actions)

---

## ⚡ Швидкий запуск за 5 секунд

### Windows
Двічі клацніть **`demo_windows.bat`** — скрипт сам:
1. знайде Python (або підкаже, як встановити);
2. створить `.venv` та встановить усі залежності;
3. прожене весь набір unit-тестів;
4. згенерує вертикальне відео `1080x1920` у **офлайн-режимі** (без API-ключів
   та без системного FFmpeg — використовується вбудований `imageio-ffmpeg`);
5. перегенерує дашборд Mission Control (`docs\index.html`);
6. автоматично відкриє готовий `.mp4` у стандартному програвачі.

### Linux / macOS
```bash
./demo.sh
# або напряму:
uv run python -m src.main --dry-run
uv run python -m src.dashboard
```

---

## 🏗️ Архітектура системи

ASCII-варіант:

```
OpenRouter LLM ──► Critic (LLM-as-a-Judge) ──► SQLite Queue ──► FFmpeg Renderer ──► TikTok API v2 ──► GitHub Actions
 (rate limiter)     (self-correction loop)      (database.db)   (potato-PC FX)      (OAuth2)          (daily cron)
        ▲                                                                                │
        └──────────── TikTok Analytics (closed-loop few-shot feedback) ◄────────────────┘
```

---

## ✨ Ключові інженерні рішення

- **Стійкість до rate-limit** — Sliding-Window Rate Limiter + миттєвий
  failover на інші `:free` моделі при HTTP 429 (жодного зависання).
- **Динамічне виявлення моделей** — автоматичний пошук здорових безкоштовних
  text-generation моделей на OpenRouter.
- **Курований офлайн-фолбек** — банк із 10 готових українських сценаріїв, що
  гарантує роботу конвеєра навіть без інтернету та API-ключів.
- **Multi-Agent LLM-as-a-Judge** — окремий Critic-агент (`critic.py`) оцінює
  кожен сценарій за гумором, чистотою української та абсурдним контрастом
  (зважена оцінка 0.4/0.3/0.3), з крос-модельним anti-bias вибором і
  детермінованим офлайн-евристичним суддею.
- **Обмежена самокорекція (Best-of-N)** — відхилені сценарії переписуються з
  точним фідбеком критика до `CRITIC_MAX_REVISION_ROUNDS` раундів, зберігаючи
  найвищу оцінку для кожного слота.
- **Детермінований FFmpeg-статтер** — `select`-базований динамічний дроп FPS
  (60 → 0.4) без невалідних time-varying `fps`-виразів.
- **5 режимів «смерті» ПК** — `thermal_meltdown`, `bsod_crash`,
  `powerpoint_slideshow`, `jet_takeoff`, `vram_artifact_hell` з унікальною
  FFmpeg-хореографією (синій екран, артефакти VRAM, турбінний розгін тощо).
- **Український нейро-голос (edge-tts)** — озвучення сценаріїв голосами
  `uk-UA-OstapNeural` / `uk-UA-PolinaNeural` з кешуванням і повною
  офлайн-безпекою (мовчки пропускається без мережі).
- **Автентичний MSI Afterburner OSD** — бурштиновий RivaTuner-оверлей
  (GPU/VRAM/CPU/FAN/FPS) у верхньому лівому куті кожного відео.
- **Замкнений цикл аналітики** — синхронізація метрик TikTok
  (перегляди/лайки/коментарі/репости) назад у `database.db` та few-shot
  ін'єкція найуспішніших сценаріїв у промпт генератора.
- **Mission Control Dashboard** — самодостатній dark-mode дашборд
  (`docs/index.html`) з KPI-картками, Chart.js-графіками та інтерактивною
  стрічкою сценаріїв, готовий до хостингу на GitHub Pages.
- **Життєвий цикл OAuth2** — автоматичний refresh та ротація токенів TikTok.
- **Stateless CI** — збереження стану черги `database.db` та дашборду назад у
  репозиторій через GitHub Actions.

---

## 📁 Структура проєкту

```
.
├── .github/workflows/daily_post.yml   # 24/7 автопостинг (cron + manual)
├── assets/
│   ├── loops/                         # вертикальні .mp4 лупи реакцій
│   ├── audio/                         # фонові SFX (вентилятор, будильник…)
│   ├── fonts/                         # жирний кириличний .ttf шрифт
│   └── tts/                           # кешовані .mp3 озвучки (не в Git)
├── docs/
│   └── index.html                     # Mission Control дашборд (GitHub Pages)
├── output/                            # тимчасові зрендерені відео
├── src/
│   ├── config.py                      # шляхи, константи, FFmpeg-резолвер
│   ├── database.py                    # SQLite-шар (схема + CRUD + міграції)
│   ├── exceptions.py                  # спільна ієрархія помилок
│   ├── rate_limiter.py                # sliding-window + failover-роутер
│   ├── planner.py                     # Stage 3 — OpenRouter + офлайн-фолбек
│   ├── critic.py                      # Multi-Agent QC — LLM-as-a-Judge
│   ├── renderer.py                    # Stage 4 — FFmpeg-конвеєр + OSD
│   ├── tts.py                         # edge-tts озвучка (офлайн-безпечна)
│   ├── publisher.py                   # Stage 5 — TikTok API v2 + OAuth2
│   ├── analytics.py                   # TikTok-аналітика (замкнений цикл)
│   ├── dashboard.py                   # генератор Mission Control дашборду
│   └── main.py                        # оркестратор конвеєра
├── tests/                             # unit-тести (unittest)
├── demo_windows.bat                   # one-click демо для Windows
├── demo.sh                            # one-click демо для Linux/macOS
├── pyproject.toml / requirements.txt  # залежності (uv + pip)
├── .env.example                       # шаблон змінних середовища
└── database.db                        # SQLite-черга (трекається Git)
```

---

## ⚙️ Налаштування бойового автопостингу

### 1. Змінні середовища (`.env`)

| Змінна | Призначення |
|--------|-------------|
| `OPENROUTER_API_KEY` | Ключ доступу до OpenRouter API |
| `TIKTOK_CLIENT_KEY` | Ключ клієнта TikTok |
| `TIKTOK_CLIENT_SECRET` | Секрет клієнта TikTok |
| `TIKTOK_REFRESH_TOKEN` | Refresh-токен TikTok (заповнюється автоматично) |
| `TIKTOK_REDIRECT_URI` | Callback URL для OAuth2 (за замовч. `https://example.com/callback`) |
| `ENABLE_OFFLINE_FALLBACK` | Увімкнути офлайн-фолбек (`true`/`false`) |

### 2. OAuth2-налаштування TikTok (одноразово)

```bash
# 1. Отримати URL авторизації
uv run python -m src.publisher --auth-url

# 2. Відкрити URL у браузері, авторизуватись і скопіювати callback-URL
uv run python -m src.publisher --exchange-code "<CODE_OR_URL>"
```

### 3. Локальний запуск

```bash
uv run python -m src.main --dry-run      # прев'ю без публікації
uv run python -m src.main                # повний цикл + публікація
uv run python -m src.main --sync-metrics # синхронізація аналітики + цикл
uv run python -m src.renderer --preview  # лише рендер наступного сценарію
uv run python -m src.analytics --sync-metrics  # лише синхронізація метрик
uv run python -m src.analytics --top     # топ-сценарії за залученістю
uv run python -m src.dashboard           # перегенерувати docs/index.html
```

### 4. GitHub Secrets для 24/7 хмари

Додайте в **Settings → Secrets and variables → Actions**:

`OPENROUTER_API_KEY`, `TIKTOK_CLIENT_KEY`, `TIKTOK_CLIENT_SECRET`,
`TIKTOK_REFRESH_TOKEN`, `TIKTOK_REDIRECT_URI`.

Пайплайн запускається щодня о **15:00 UTC** (17:00 за Києвом) або вручну
кнопкою **"Run workflow"** (з опцією `dry_run` для захисту проєкту).
