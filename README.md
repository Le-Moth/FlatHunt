# FlatHunt — этапы 1–2

**FlatHunt — Your True Cost of Renting.** AI-аудитор арендных объявлений, который
считает реальную стоимость жилья, а не только цену из заголовка.

В репозитории реализованы **этапы 1 и 2 из ТЗ**:

- этап 1 — каркас сайта, SQLite-схема и защита входных данных;
- этап 2 — Qwen 3.8 27B, строгая JSON Schema и независимый Evidence Validator.

RAG, True Cost Engine, рейтинги и полный фронтенд появятся на следующих этапах.
Здесь нет мок-ответов, которые имитировали бы их работу.

---

## Что реализовано

| Подзадача | Файл | Статус |
|---|---|---|
| **T1.1** — конфиг одного рынка `load_market_config()` | `backend/config.py`, `knowledge_base/markets/tbilisi_ge.json` | ✅ |
| **T1.2** — `validate_raw_listing()` | `backend/services/input_cleaner.py` | ✅ |
| **T1.2** — `normalize_listing_text()` | `backend/services/input_cleaner.py` | ✅ |
| **T1.2** — `extract_text_from_image()` | `backend/services/input_cleaner.py` | ✅ |
| **T2.1** — `get_qwen_extraction_schema()` | `backend/schemas.py` | ✅ |
| **T2.2** — `build_extraction_prompt()` | `backend/services/qwen_extractor.py` | ✅ |
| **T2.2** — `call_qwen_api()` с retry и таймаутом | `backend/services/qwen_extractor.py` | ✅ |
| **T2.3** — `verify_quote_in_text()` | `backend/services/evidence_validator.py` | ✅ |
| **T2.3** — `sanitize_and_validate_extraction()` | `backend/services/evidence_validator.py` | ✅ |
| **R3.1** — структурированные ошибки ввода | `backend/routes/listings.py` | ✅ |
| **R3.2** — `503`/`502` без мок-данных и удаления объявлений | `backend/routes/listings.py` | ✅ |
| Каркас БД: 6 таблиц из раздела 2 ТЗ | `backend/models.py`, `backend/database.py` | ✅ |
| FastAPI + статика + демо-страница этапа 2 | `backend/app.py`, `frontend/` | ✅ |
| Тесты | `tests/` | ✅ 98 passed |

### Чего здесь сознательно нет

- RAG по риелторским схемам (этап 3);
- True Cost Engine и маршрутов (этап 4);
- Red Flag Radar, Deal Score, Data Confidence (этап 5);
- полного REST API проектов и сравнения (этап 6);
- scatter-графика, слайдеров и таблицы (этап 7);
- evaluation suite на 100 объявлениях (этап 8).

---

## Структура

```
flathunt/
├── .env.example
├── requirements.txt
├── README.md
├── backend/
│   ├── app.py                      # FastAPI, health, markets, статика
│   ├── config.py                   # настройки + load_market_config() (T1.1)
│   ├── database.py                 # SQLite, сессии, PRAGMA foreign_keys/WAL
│   ├── models.py                   # Project, UserPoint, Listing, ExtractedField,
│   │                               # RiskFlag, CostSnapshot
│   ├── schemas.py                  # Pydantic-контракты + JSON Schema Qwen (T2.1)
│   ├── routes/
│   │   └── listings.py             # validate, extract-image, extract
│   └── services/
│       ├── input_cleaner.py        # T1.2 + OCR-адаптер
│       ├── qwen_extractor.py       # T2.2: промпт, вызов, retry, JSON Schema
│       └── evidence_validator.py   # T2.3: проверка цитат и обнуление галлюцинаций
├── knowledge_base/
│   └── markets/
│       └── tbilisi_ge.json         # единственный поддерживаемый рынок
├── frontend/
│   ├── index.html                  # проверка текста + AI-аудит
│   └── css/styles.css
└── tests/
    ├── test_config.py
    ├── test_input_cleaner.py
    ├── test_database.py
    ├── test_schemas.py
    ├── test_qwen_extractor.py
    ├── test_evidence_validator.py
    └── test_api.py
```

---

## Быстрый старт (Windows)

```powershell
cd flathunt
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Откройте .env и заполните QWEN_API_KEY
uvicorn backend.app:app --reload --port 8000
```

Для Groq используется OpenAI-совместимый endpoint:

```dotenv
QWEN_API_KEY=ваш_ключ
QWEN_BASE_URL=https://api.groq.com/openai/v1
QWEN_MODEL=qwen/qwen3.8-27b
QWEN_TIMEOUT_SEC=25
QWEN_MAX_RETRIES=2
```

Можно использовать `GROQ_API_KEY` вместо `QWEN_API_KEY`. Реальный `.env`
исключён из git.

Открыть:

- сайт — <http://127.0.0.1:8000/>
- Swagger — <http://127.0.0.1:8000/docs>
- health — <http://127.0.0.1:8000/api/health>

При первом старте в корне `flathunt/` создаётся `flathunt.db` (путь можно
переопределить через `FLATHUNT_DATABASE_URL`).

### Тесты

```powershell
python -m pytest -q
```

Ожидаемый результат: `98 passed`. Тесты не ходят в сеть: вызов Qwen
подменяется моками.

---

## API

### `GET /api/health`

Проверяет API, реальное подключение к SQLite и загрузку конфига рынка.
Если что-то сломано — возвращает `503` и `status="degraded"`, а не врёт `ok`.

```json
{
  "status": "ok",
  "stage": 2,
  "version": "0.2.0",
  "default_market": "tbilisi_ge",
  "database": "ok",
  "market": "ok",
  "market_error": null,
  "database_error": null
}
```

### `GET /api/markets/{market_id}`

Публичный просмотр конфига. Для неизвестного рынка — `404`.

### `POST /api/listings/validate`

Всегда возвращает `200` со структурным результатом: UI должен показать ошибку
конкретной карточки, не сбрасывая остальные (R3.1).

```powershell
$body = @{
  raw_text = "Сдаётся квартира в Тбилиси, 1200 GEL в месяц, залог 1 месяц, коммуналка отдельно."
} | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/listings/validate `
  -ContentType "application/json" `
  -Body $body
```

Валидный ответ:

```json
{
  "is_valid": true,
  "error_code": null,
  "error_message": null,
  "suggestion": null,
  "normalized": {
    "original_text": "Сдаётся квартира...",
    "cleaned_text": "Сдаётся квартира...",
    "detected_language": "ru"
  }
}
```

Невалидный ответ:

```json
{
  "is_valid": false,
  "error_code": "UNUSABLE_CONTENT",
  "error_message": "В тексте нет ни ключевых слов аренды, ни цены...",
  "suggestion": "Добавьте описание квартиры, цену и условия аренды.",
  "normalized": {
    "original_text": "asdfghjkl 12345 !!!",
    "cleaned_text": "asdfghjkl 12345 !!!",
    "detected_language": "en"
  }
}
```

### `POST /api/listings/extract-image`

`multipart/form-data`, поле `file`. Принимает только PNG/JPEG/WEBP.

| Ситуация | HTTP | `error_code` |
|---|---|---|
| `.txt`, `.zip`, `.exe` | `415` | `UNSUPPORTED_MIME` |
| подмена расширения/магических байтов | `415` | `MIME_MISMATCH` |
| битое изображение | `415` | `CORRUPTED_IMAGE` |
| слишком большой файл | `415` | `FILE_TOO_LARGE` |
| Tesseract не установлен | `503` | `OCR_UNAVAILABLE` |
| текст не распознан | `422` | `OCR_NO_TEXT` |

Успешный ответ содержит `text`, `validation` и `normalized`.

### `POST /api/listings/extract`

Полный пайплайн этапа 2: **validate → Qwen → Evidence Validator**.
Эндпоинт stateless: в БД ничего не пишет, сохранение появится на этапе 6.

```powershell
$body = @{
  raw_text = @"
Сдаётся 2-комнатная квартира в Тбилиси, 1200 GEL в месяц.
Коммунальные платежи отдельно, залог 1 месяц. Без договора, только наличными.
Комиссия агенту 50% от месячной аренды.
"@
} | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/listings/extract `
  -ContentType "application/json" `
  -Body $body
```

Упрощённый ответ:

```json
{
  "market_id": "tbilisi_ge",
  "model": "qwen/qwen3.8-27b",
  "validation": {"is_valid": true},
  "normalized": {"detected_language": "ru"},
  "extraction": {
    "rent": {
      "amount": 1200,
      "currency": "GEL",
      "period": "month",
      "status": "confirmed",
      "evidence": "1200 GEL в месяц",
      "quote_verified": true,
      "quote_start_idx": 53,
      "quote_end_idx": 70,
      "quote_match_type": "exact"
    },
    "warnings": [],
    "evidence_summary": {
      "checked_quotes": 8,
      "verified_quotes": 8,
      "dropped_claims": 0
    }
  }
}
```

Если модель выдумала сумму или цитату, поле обнуляется, `status` становится
`unknown`, а в `warnings` появляется запись `unverified_ai_claim_dropped`.

| Ситуация | HTTP | `error_code` |
|---|---|---|
| мусорный/пустой текст | `422` | код из `validate_raw_listing` |
| неизвестный рынок | `404` | `MARKET_NOT_FOUND` |
| Qwen недоступен после retry | `503` | `AI_SERVICE_UNAVAILABLE` |
| ответ не соответствует схеме | `502` | `AI_INVALID_SCHEMA` |
| ответ вообще не JSON | `502` | `AI_INVALID_JSON` |

---

## Коды ошибок валидации

| Код | Когда срабатывает |
|---|---|
| `EMPTY_TEXT` | пустая строка / только пробелы / не строка |
| `UNUSABLE_CONTENT` | мусор, нет ключевых слов аренды и нет цены с валютой/периодом |
| `TOO_SHORT` | после очистки меньше 30 символов |
| `TRUNCATED_TEXT` | меньше 60 символов, нет цены, нет завершающей пунктуации |

`asdfghjkl 12345 !!!` намеренно даёт `UNUSABLE_CONTENT`, а не `TOO_SHORT`:
проверка «мусорности» идёт раньше проверки длины, как в примере ТЗ.

---

## Ключевые решения

1. **Один рынок — один конфиг.** `load_market_config("warsaw_pl")` бросает
   `ValueError`, а не подставляет Тбилиси. ID рынка проверяется регуляркой,
   поэтому `../../etc/passwd` не может выйти за пределы `knowledge_base/markets`.
2. **`original_text` неприкосновенен.** Очистка возвращает копию, а исходная
   строка сохраняется байт-в-байт — именно по ней Evidence Validator ищет
   цитаты и возвращает координаты `[start_idx, end_idx]`.
3. **No evidence, no fact — на уровне Python.** Модель может ошибиться, но
   `sanitize_and_validate_extraction()` независимо проверяет каждую цитату.
   Нет цитаты — нет факта: значение `null`, `status="unknown"`, предупреждение.
4. **`unknown ≠ 0`.** Если коммуналка, комиссия или депозит не указаны, код не
   подставляет ноль. Это критично для будущего True Cost Engine.
5. **Retry только для временных сбоев.** `timeout`, обрыв сети, `408/409/425/429`
   и `5xx` повторяются с backoff `1s`, `2s`; `401/403` не повторяются.
   При исчерпании попыток — `AIServiceUnavailableError`, без мок-данных.
6. **Строгая схема.** `additionalProperties=false`, все поля обязательны,
   `temperature=0.0`, `response_format={"type": "json_object"}`. Ответ вне схемы
   не попадает в приложение.
7. **Промпт-инъекции.** Текст объявления передаётся как недоверенные данные
   между маркерами `<<<LISTING_START>>>` / `<<<LISTING_END>>>`; system-промпт
   прямо запрещает выполнять инструкции из текста.
8. **OCR не подменяется мок-текстом.** Если Tesseract недоступен, API вернёт
   `503 OCR_UNAVAILABLE` с инструкцией.
9. **Детерминизм.** Определение языка сделано эвристикой по алфавитам, а не
   вероятностной моделью: одинаковый текст всегда даёт одинаковый результат
   (важно для R2.3).
10. **SQLite настроен по-взрослому.** `foreign_keys=ON`, WAL, каскадное удаление,
    уникальность `(listing_id, field_name)` и `cost_snapshots.listing_id`.

---

## Известные ограничения

- Поддерживается только `tbilisi_ge`; валюта — GEL. Новый рынок добавляется
  отдельным JSON-файлом без изменения кода.
- Для AI-аудита нужен `QWEN_API_KEY`. Без ключа текстовый ввод и OCR работают,
  а `/api/listings/extract` возвращает понятную `503`.
- Evidence Validator проверяет **наличие цитаты**, а не арифметику модели:
  если цитата реальна, но модель неверно посчитала сумму, это будет поймано
  на этапе evaluation и True Cost Engine.
- OCR требует установленного [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
  и языковых данных (`FLATHUNT_OCR_LANGS`, по умолчанию `eng+rus`).
- Нет авторизации, rate limiting и миграций Alembic: это хакатонный прототип.
- RAG-модуль (этап 3) будет описывать рыночные практики и бытовые риски, но
  **не заменяет юридическую консультацию**.

---

## Что проверяет тестовый набор

- загрузка валидного/несуществующего/битого конфига рынка и защита от
  path traversal;
- пустой текст, 10 символов, мусор, обрезанное и валидное объявление;
- сохранность `original_text`, удаление HTML/скриптов/невидимых символов;
- определение `ru/en/ka/pl/mixed`;
- отказ для `.txt`, замаскированного `.zip`, битого PNG, пустого и слишком
  большого файла;
- успешный OCR-путь через подменяемый адаптер;
- JSON Schema: эталонный ответ, отсутствие `evidence`, неверный enum;
- промпт: system-правила, рынок, валюта, недоверенный текст;
- Qwen: `temperature=0.0`, JSON mode, markdown-обёртка, вырезание JSON,
  невалидный JSON, нарушение схемы;
- retry: `503`, `Timeout`, восстановление после сбоя, отсутствие retry на `401`;
- Evidence Validator: точная цитата, перенос строки, HTML-теги, галлюцинация,
  обнуление суммы/статуса, фильтрация рисков и противоречий;
- API: `/extract` успешно, галлюцинация обнуляется, мусор не доходит до Qwen,
  `404` для рынка, `503` при недоступном AI, `502` при нарушении схемы;
- персистентность всех шести таблиц и каскадное удаление;
- health, конфиг рынка, валидация, загрузка изображения, статика и Swagger.
