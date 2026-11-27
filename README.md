# FlatHunt — этап 1

**FlatHunt — Your True Cost of Renting.** AI-аудитор арендных объявлений, который
считает реальную стоимость жилья, а не только цену из заголовка.

В этом репозитории реализован **строго этап 1 из ТЗ**: базовый каркас сайта,
SQLite-схема и защита входных данных. Qwen, RAG, True Cost Engine, рейтинги и
полный фронтенд появятся на следующих этапах — здесь нет мок-ответов, которые
имитировали бы их работу.

---

## Что реализовано

| Подзадача | Файл | Статус |
|---|---|---|
| **T1.1** — конфиг одного рынка `load_market_config()` | `backend/config.py`, `knowledge_base/markets/tbilisi_ge.json` | ✅ |
| **T1.2** — `validate_raw_listing()` | `backend/services/input_cleaner.py` | ✅ |
| **T1.2** — `normalize_listing_text()` | `backend/services/input_cleaner.py` | ✅ |
| **T1.2** — `extract_text_from_image()` | `backend/services/input_cleaner.py` | ✅ |
| **R3.1** — понятные структурированные ошибки без падения API | `backend/routes/listings.py` | ✅ |
| Каркас БД: 6 таблиц из раздела 2 ТЗ | `backend/models.py`, `backend/database.py` | ✅ |
| Точка входа FastAPI + статика | `backend/app.py` | ✅ |
| Демо-страница этапа 1 | `frontend/index.html`, `frontend/css/styles.css` | ✅ |
| Тесты | `tests/` | ✅ 47 passed |

### Чего здесь сознательно нет

- вызовов Qwen 3.8 27B и Evidence Validator (этап 2);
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
│   ├── app.py                 # FastAPI, /api/health, /api/markets/{id}, статика
│   ├── config.py              # настройки + load_market_config() (T1.1)
│   ├── database.py            # SQLite, сессии, PRAGMA foreign_keys/WAL
│   ├── models.py              # Project, UserPoint, Listing, ExtractedField,
│   │                          # RiskFlag, CostSnapshot
│   ├── schemas.py             # Pydantic-контракты этапа 1
│   ├── routes/
│   │   └── listings.py        # /validate и /extract-image
│   └── services/
│       └── input_cleaner.py   # T1.2 + OCR-адаптер
├── knowledge_base/
│   └── markets/
│       └── tbilisi_ge.json    # единственный поддерживаемый рынок
├── frontend/
│   ├── index.html             # демо-проверка объявления
│   └── css/styles.css
└── tests/
    ├── test_config.py
    ├── test_input_cleaner.py
    ├── test_database.py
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
uvicorn backend.app:app --reload --port 8000
```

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

Ожидаемый результат: `47 passed`.

---

## API этапа 1

### `GET /api/health`

Проверяет API, реальное подключение к SQLite и загрузку конфига рынка.
Если что-то сломано — возвращает `503` и `status="degraded"`, а не врёт
`ok`.

```json
{
  "status": "ok",
  "stage": 1,
  "version": "0.1.0",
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
   строка сохраняется байт-в-байт — это обязательное условие для подсветки
   цитат на этапе 2 и D4.2.
3. **`unknown ≠ 0` уже на входе.** Если цену/коммуналку нельзя подтвердить,
   этап 1 не выдумывает ноль, а честно отклоняет мусор. Финансовая логика
   появится на этапе 4.
4. **OCR не подменяется мок-текстом.** Если Tesseract недоступен, API вернёт
   `503 OCR_UNAVAILABLE` с инструкцией. Адаптер `_run_ocr()` легко заменить
   на VLM на этапе 2.
5. **Детерминизм.** Определение языка сделано эвристикой по алфавитам, а не
   вероятностной моделью: одинаковый текст всегда даёт одинаковый результат
   (важно для R2.3).
6. **SQLite настроен по-взрослому.** `foreign_keys=ON`, WAL, каскадное удаление,
   уникальность `(listing_id, field_name)` и `cost_snapshots.listing_id`.
   Сырой `raw_text` хранится в `Text`, а не обрезается.

---

## Известные ограничения

- Поддерживается только `tbilisi_ge`; валюта — GEL. Новый рынок добавляется
  отдельным JSON-файлом без изменения кода.
- OCR требует установленного [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
  и языковых данных (`FLATHUNT_OCR_LANGS`, по умолчанию `eng+rus`). Без него
  текстовый ввод работает полностью, а загрузка фото возвращает понятную `503`.
- Эвристика обрезанного текста консервативна: короткое объявление без цены и
  без завершающей пунктуации может быть отклонено — это осознанная защита R3.1,
  пользователь получает подсказку вставить текст целиком.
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
- персистентность всех шести таблиц и каскадное удаление;
- health, конфиг рынка, валидация, загрузка изображения, статика и Swagger.
