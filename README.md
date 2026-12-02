# Potato PC Benchmark 🥔💻

Автоматизований конвеєр TikTok-контенту, який генерує сатиричні відео про
запуск **GTA 6** на слабких ноутбуках.

## Огляд проєкту

Проєкт автоматично створює вертикальні відео для TikTok у кілька етапів:

1. **Планування** — генерація сатиричних сценаріїв через OpenRouter API.
2. **Рендеринг** — збірка відео за допомогою FFmpeg (реакційні лупи, звук, текст).
3. **Публікація** — завантаження готових відео через TikTok API.

## Архітектура

```
.
├── .github/workflows/   # CI/CD (GitHub Actions)
├── assets/
│   ├── loops/           # 6 вертикальних .mp4 лупи реакцій персонажів
│   ├── audio/           # фонові звукові ефекти
│   └── fonts/           # жирний кириличний .ttf шрифт
├── output/              # тимчасові зрендерені відео
├── src/
│   ├── config.py        # шляхи, константи, завантаження .env
│   ├── database.py      # SQLite-шар (схема + CRUD)
│   ├── planner.py       # Stage 3 — OpenRouter (заглушка)
│   ├── renderer.py      # Stage 4 — FFmpeg (заглушка)
│   ├── publisher.py     # Stage 5 — TikTok API (заглушка)
│   └── main.py          # оркестратор конвеєра (заглушка)
├── .env.example         # шаблон змінних середовища
├── .env                 # локальні секрети (ігнорується Git)
└── database.db          # SQLite-база (створюється автоматично)
```

## Локальне налаштування (uv)

```bash
# 1. Встановити залежності
uv sync

# 2. Скопіювати шаблон змінних середовища та заповнити ключі
cp .env.example .env

# 3. Ініціалізувати базу даних
uv run python -c "from src.database import init_db; init_db()"
```

## Розподіл ролей у команді

| Роль | Відповідальність |
|------|------------------|
| **Planner** | Генерація сценаріїв через OpenRouter (`src/planner.py`) |
| **Renderer** | FFmpeg-конвеєр рендерингу (`src/renderer.py`) |
| **Publisher** | Інтеграція з TikTok API (`src/publisher.py`) |
| **Orchestrator** | Координація етапів (`src/main.py`) |

## Змінні середовища

| Змінна | Призначення |
|--------|-------------|
| `OPENROUTER_API_KEY` | Ключ доступу до OpenRouter API |
| `TIKTOK_CLIENT_KEY` | Ключ клієнта TikTok |
| `TIKTOK_CLIENT_SECRET` | Секрет клієнта TikTok |
| `TIKTOK_REFRESH_TOKEN` | Refresh-токен TikTok |
