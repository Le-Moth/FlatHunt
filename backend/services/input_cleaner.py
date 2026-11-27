"""Очистка, нормализация и защита входных объявлений (T1.2, R3.1).

Модуль не доверяет пользовательскому вводу и не создаёт «фиктивную квартиру»
из мусора. Все ошибки возвращаются структурно, а не приводят к падению API.
"""

from __future__ import annotations

import html
import io
import re
import unicodedata
from typing import Any

from PIL import Image

from backend.config import get_settings

MIN_TEXT_LENGTH = 30
TRUNCATED_TEXT_LENGTH = 60
MIN_ALNUM_RATIO = 0.5
MAX_IMAGE_PIXELS = 40_000_000

SUPPORTED_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_MIME_ALIASES = {"image/jpg": "image/jpeg", "image/pjpeg": "image/jpeg"}

# Ключевые слова аренды на поддерживаемых языках. Проверяем подстроки,
# чтобы ловить словоформы («сдаётся», «сдаю», «сдам»).
RENTAL_KEYWORDS = (
    # ru
    "аренд",
    "сдам",
    "сдаёт",
    "сдает",
    "сдаю",
    "снять",
    "квартир",
    "комнат",
    "жиль",
    "залог",
    "депозит",
    "коммунал",
    "арендодател",
    "хозяин",
    "риелтор",
    "риэлтор",
    "посуточ",
    # en
    "rent",
    "apartment",
    "flat",
    "studio",
    "bedroom",
    "landlord",
    "tenant",
    "deposit",
    "utilities",
    "lease",
    "monthly",
    # ka
    "ბინა",
    "გირავდება",
    "ქირავდება",
    "იჯარ",
    "დეპოზიტ",
    "კომუნალურ",
    # pl
    "wynaj",
    "mieszkan",
    "pokój",
    "pokoj",
    "kaucja",
    "czynsz",
    "najem",
)

CURRENCY_TOKENS = (
    "gel",
    "usd",
    "eur",
    "rub",
    "pln",
    "gbp",
    "try",
    "zł",
    "ლარი",
    "лари",
    "₾",
    "$",
    "€",
    "£",
    "₽",
    "¥",
)

PERIOD_WORDS = (
    "месяц",
    "мес",
    "month",
    "mo",
    "თვე",
    "miesiąc",
    "miesiac",
    "week",
    "недел",
    "day",
    "сут",
    "день",
)

POLISH_HINTS = (
    "mieszkan",
    "wynaj",
    "pokój",
    "pokoj",
    "kaucj",
    "czynsz",
    "miesięcz",
    "miesiecz",
    "najem",
    "zł",
)

_INVISIBLE_RE = re.compile(
    "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]"
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_HTML_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_HTML_BLOCK_CLOSE_RE = re.compile(
    r"<\s*/\s*(?:p|div|li|tr|h[1-6]|section|article)\s*>", re.IGNORECASE
)
_HTML_TAG_RE = re.compile(r"<[^>]*>")
_SPACES_RE = re.compile(r"[ \t\f\v]+")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")
_NUMBER_RE = re.compile(r"\d")
_TERMINAL_RE = re.compile(r"[.!?…)\]]\s*$")

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"


class InputCleanerError(Exception):
    """Базовая ошибка обработки файла/изображения."""

    default_error_code = "INPUT_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        suggestion: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code or self.default_error_code
        self.suggestion = suggestion

    def to_dict(self) -> dict[str, str | None]:
        return {
            "error_code": self.error_code,
            "error_message": str(self),
            "suggestion": self.suggestion,
        }


class UnsupportedFileError(InputCleanerError):
    """Неподдерживаемый, пустой, слишком большой или битый файл."""

    default_error_code = "UNSUPPORTED_FILE"


class OCREngineUnavailableError(InputCleanerError):
    """OCR-движок недоступен — честная ошибка вместо выдуманного текста."""

    default_error_code = "OCR_UNAVAILABLE"


class OCRExtractionError(InputCleanerError):
    """Изображение прочитано, но текст не распознан."""

    default_error_code = "OCR_NO_TEXT"


def _validation_error(
    code: str,
    message: str,
    suggestion: str | None = None,
) -> dict[str, Any]:
    return {
        "is_valid": False,
        "error_code": code,
        "error_message": message,
        "suggestion": suggestion,
    }


def _clean_text(raw_text: str) -> str:
    """Детерминированная очистка без изменения исходной строки."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n")

    # Сначала раскрываем HTML-сущности, чтобы &lt;script&gt; тоже был пойман.
    text = html.unescape(text)
    text = _HTML_COMMENT_RE.sub("", text)
    text = _HTML_SCRIPT_STYLE_RE.sub("", text)
    text = _HTML_BR_RE.sub("\n", text)
    text = _HTML_BLOCK_CLOSE_RE.sub("\n", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _INVISIBLE_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")

    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MANY_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def _has_rental_keyword(text_lower: str) -> bool:
    return any(keyword in text_lower for keyword in RENTAL_KEYWORDS)


def _has_price_signal(text_lower: str) -> bool:
    """Цена = число рядом с валютой/периодом оплаты.

    Голое «12345» без валюты и периода ценой не считается — иначе мусор
    вроде «asdfghjkl 12345 !!!» проходил бы валидацию.
    """
    if not _NUMBER_RE.search(text_lower):
        return False
    has_currency = any(token in text_lower for token in CURRENCY_TOKENS)
    has_period = any(word in text_lower for word in PERIOD_WORDS)
    return has_currency or has_period


def _meaningful_ratio(text: str) -> float:
    visible = "".join(char for char in text if not char.isspace())
    if not visible:
        return 0.0
    meaningful = sum(1 for char in visible if char.isalnum())
    return meaningful / len(visible)


def validate_raw_listing(raw_text: str) -> dict[str, Any]:
    """Проверяет, что из текста вообще можно извлекать условия аренды.

    Возвращает ровно пять ключей: is_valid, error_code, error_message,
    suggestion. Не бросает исключений на пользовательский ввод.
    """
    if not isinstance(raw_text, str):
        return _validation_error(
            "EMPTY_TEXT",
            "Текст объявления отсутствует.",
            "Вставьте текст объявления или загрузите фото.",
        )

    cleaned = _clean_text(raw_text)
    if not cleaned:
        return _validation_error(
            "EMPTY_TEXT",
            "Текст объявления пуст.",
            "Вставьте текст объявления или загрузите фото.",
        )

    text_lower = cleaned.lower()
    has_keyword = _has_rental_keyword(text_lower)
    has_price = _has_price_signal(text_lower)

    # Проверяем «мусорность» до длины: пример из ТЗ
    # «asdfghjkl 12345 !!!» должен давать UNUSABLE_CONTENT, а не TOO_SHORT.
    if _meaningful_ratio(cleaned) < MIN_ALNUM_RATIO:
        return _validation_error(
            "UNUSABLE_CONTENT",
            "Текст состоит в основном из случайных символов и не похож на объявление.",
            "Вставьте реальное описание квартиры с ценой и условиями аренды.",
        )
    if not has_keyword and not has_price:
        return _validation_error(
            "UNUSABLE_CONTENT",
            "В тексте нет ни ключевых слов аренды, ни цены с валютой/периодом оплаты.",
            "Добавьте описание квартиры, цену и условия аренды.",
        )

    if len(cleaned) < MIN_TEXT_LENGTH:
        return _validation_error(
            "TOO_SHORT",
            f"Текст слишком короткий: {len(cleaned)} символов, минимум {MIN_TEXT_LENGTH}.",
            "Добавьте описание, цену и условия аренды.",
        )

    # Консервативная эвристика обрезанного текста: коротко, без цены,
    # без завершающей пунктуации и последний символ — буква/цифра.
    last_char = cleaned[-1]
    if (
        len(cleaned) < TRUNCATED_TEXT_LENGTH
        and not has_price
        and last_char.isalnum()
        and not _TERMINAL_RE.search(cleaned)
    ):
        return _validation_error(
            "TRUNCATED_TEXT",
            "Похоже, текст обрезан: нет цены и текст заканчивается на полуслове.",
            "Вставьте объявление целиком, включая цену и условия аренды.",
        )

    return {
        "is_valid": True,
        "error_code": None,
        "error_message": None,
        "suggestion": None,
    }


def _detect_language(cleaned_text: str) -> str:
    """Эвристика по алфавитам: ru / en / ka / pl / mixed.

    Детерминирована (важно для R2.3) и не зависит от длины текста так
    сильно, как langdetect на коротких объявлениях.
    """
    counts = {"ka": 0, "ru": 0, "latin": 0, "other": 0}
    for char in cleaned_text:
        if not char.isalpha():
            continue
        code = ord(char)
        if 0x10A0 <= code <= 0x10FF or 0x1C90 <= code <= 0x1CBF:
            counts["ka"] += 1
        elif 0x0400 <= code <= 0x052F:
            counts["ru"] += 1
        elif (
            0x0041 <= code <= 0x005A
            or 0x0061 <= code <= 0x007A
            or 0x00C0 <= code <= 0x024F
            or 0x1E00 <= code <= 0x1EFF
        ):
            counts["latin"] += 1
        else:
            counts["other"] += 1

    total = sum(counts.values())
    if total == 0:
        return "mixed"

    dominant_script, dominant_count = max(counts.items(), key=lambda item: item[1])
    if dominant_count / total < 0.8 or dominant_script == "other":
        return "mixed"

    if dominant_script == "ka":
        return "ka"
    if dominant_script == "ru":
        return "ru"

    lowered = cleaned_text.lower()
    if any(hint in lowered for hint in POLISH_HINTS) or any(
        char in lowered for char in "ąćęłńóśźż"
    ):
        return "pl"
    return "en"


def normalize_listing_text(raw_text: str) -> dict[str, str]:
    """Сохраняет original_text байт-в-байт и возвращает cleaned_text + язык."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text должен быть строкой")

    cleaned = _clean_text(raw_text)
    return {
        "original_text": raw_text,
        "cleaned_text": cleaned,
        "detected_language": _detect_language(cleaned),
    }


def _normalize_mime_type(mime_type: str | None) -> str:
    if not mime_type or not isinstance(mime_type, str):
        return ""
    normalized = mime_type.split(";")[0].strip().lower()
    return _MIME_ALIASES.get(normalized, normalized)


def _magic_bytes_match(file_bytes: bytes, mime_type: str) -> bool:
    if mime_type == "image/png":
        return file_bytes.startswith(_PNG_MAGIC)
    if mime_type == "image/jpeg":
        return file_bytes.startswith(_JPEG_MAGIC)
    if mime_type == "image/webp":
        return (
            len(file_bytes) >= 12
            and file_bytes[:4] == b"RIFF"
            and file_bytes[8:12] == b"WEBP"
        )
    return False


def _verify_image(file_bytes: bytes) -> None:
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            width, height = image.size
            image.verify()
    except Image.DecompressionBombError as exc:
        raise UnsupportedFileError(
            "Изображение слишком большое по количеству пикселей.",
            error_code="IMAGE_TOO_LARGE",
            suggestion="Загрузите изображение меньшего разрешения или вставьте текст.",
        ) from exc
    except Exception as exc:
        raise UnsupportedFileError(
            "Файл повреждён или не является изображением.",
            error_code="CORRUPTED_IMAGE",
            suggestion="Загрузите PNG, JPEG или WEBP либо вставьте текст вручную.",
        ) from exc

    if width <= 0 or height <= 0:
        raise UnsupportedFileError(
            "У изображения некорректные размеры.",
            error_code="CORRUPTED_IMAGE",
            suggestion="Загрузите другое изображение или вставьте текст вручную.",
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise UnsupportedFileError(
            "Изображение слишком большое по количеству пикселей.",
            error_code="IMAGE_TOO_LARGE",
            suggestion="Загрузите изображение меньшего разрешения или вставьте текст.",
        )


def _run_ocr(file_bytes: bytes, mime_type: str) -> str:
    """OCR-адаптер. Легко подменяется в тестах и на этапе 2 — на VLM."""
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise OCREngineUnavailableError(
            "OCR-модуль не установлен.",
            suggestion="Установите pytesseract и Tesseract OCR или вставьте текст вручную.",
        ) from exc

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise OCREngineUnavailableError(
            "OCR-движок Tesseract не установлен или недоступен.",
            suggestion=(
                "Установите Tesseract OCR (https://github.com/UB-Mannheim/tesseract/wiki) "
                "или вставьте текст объявления вручную."
            ),
        ) from exc

    settings = get_settings()
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            image.load()
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            text = pytesseract.image_to_string(
                image,
                lang=settings.ocr_languages,
                timeout=settings.ocr_timeout_sec,
            )
    except RuntimeError as exc:
        raise OCRExtractionError(
            "OCR не успел обработать изображение.",
            error_code="OCR_TIMEOUT",
            suggestion="Попробуйте изображение меньшего размера или вставьте текст вручную.",
        ) from exc
    except Exception as exc:  # pragma: no cover - зависит от окружения
        raise OCREngineUnavailableError(
            "OCR-движок не смог обработать изображение.",
            suggestion=(
                "Проверьте установку языковых данных Tesseract "
                f"({settings.ocr_languages}) или вставьте текст вручную."
            ),
        ) from exc

    return text or ""


def extract_text_from_image(file_bytes: bytes, mime_type: str) -> str:
    """Проверяет файл и распознаёт текст объявления с картинки.

    Бросает UnsupportedFileError для неподдерживаемого/битого файла,
    OCREngineUnavailableError если OCR недоступен, OCRExtractionError если
    текст не найден. Никаких мок-данных вместо распознанного текста.
    """
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise UnsupportedFileError(
            "Файл не передан или передан в неверном формате.",
            error_code="INVALID_FILE",
            suggestion="Прикрепите PNG, JPEG или WEBP.",
        )

    data = bytes(file_bytes)
    if not data:
        raise UnsupportedFileError(
            "Загружен пустой файл.",
            error_code="EMPTY_FILE",
            suggestion="Прикрепите PNG, JPEG или WEBP.",
        )

    normalized_mime = _normalize_mime_type(mime_type)
    if normalized_mime not in SUPPORTED_IMAGE_TYPES:
        raise UnsupportedFileError(
            f"Формат '{mime_type or 'неизвестен'}' не поддерживается.",
            error_code="UNSUPPORTED_MIME",
            suggestion="Поддерживаются только PNG, JPEG и WEBP.",
        )

    settings = get_settings()
    if len(data) > settings.max_image_bytes:
        limit_mb = settings.max_image_bytes / (1024 * 1024)
        raise UnsupportedFileError(
            f"Файл слишком большой (лимит {limit_mb:.0f} МБ).",
            error_code="FILE_TOO_LARGE",
            suggestion="Сожмите изображение или вставьте текст вручную.",
        )

    if not _magic_bytes_match(data, normalized_mime):
        raise UnsupportedFileError(
            "Содержимое файла не соответствует заявленному формату изображения.",
            error_code="MIME_MISMATCH",
            suggestion="Загрузите настоящий PNG, JPEG или WEBP.",
        )

    _verify_image(data)
    text = _run_ocr(data, normalized_mime).strip()
    if len(text) < 3:
        raise OCRExtractionError(
            "На изображении не удалось распознать текст.",
            suggestion="Загрузите более чёткое фото или вставьте текст вручную.",
        )
    return text
