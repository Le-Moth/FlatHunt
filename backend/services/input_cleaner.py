"""Input cleaning, normalization, and protection for listings (T1.2, R3.1).

The module does not trust user input and never creates a "fake apartment" from
garbage. Every error is returned structurally instead of crashing the API.
Photos are read by the multimodal model first; Tesseract OCR is a fallback.
"""

from __future__ import annotations

import html
import io
import re
import unicodedata
from typing import Any

from PIL import Image

from backend.config import get_settings
from backend.services.vision_extractor import (
    VisionExtractionError,
    extract_text_with_vision,
)

MIN_TEXT_LENGTH = 30
TRUNCATED_TEXT_LENGTH = 60
MIN_ALNUM_RATIO = 0.5
MAX_IMAGE_PIXELS = 40_000_000

SUPPORTED_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})
_MIME_ALIASES = {"image/jpg": "image/jpeg", "image/pjpeg": "image/jpeg"}

# Rental keywords in supported languages. Substrings are used to catch word
# forms such as "rent" and "renting" (and the Russian stems below).
RENTAL_KEYWORDS = (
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
    "month",
    "mo",
    "месяц",
    "мес",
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
    """Base error for file or image processing."""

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
    """Unsupported, empty, too large, or corrupted file."""

    default_error_code = "UNSUPPORTED_FILE"


class OCREngineUnavailableError(InputCleanerError):
    """Neither the vision model nor OCR could read the image."""

    default_error_code = "OCR_UNAVAILABLE"


class OCRExtractionError(InputCleanerError):
    """The image was readable, but no text was found."""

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
    """Deterministic cleaning that never mutates the original string."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n")

    # Decode HTML entities first so that &lt;script&gt; is caught too.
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
    """A price is a number next to a currency or a payment period.

    A bare "12345" without currency or period is not a price; otherwise garbage
    such as "asdfghjkl 12345 !!!" would pass validation.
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
    """Check whether rental terms can be extracted from the text at all.

    Returns exactly five keys: is_valid, error_code, error_message, suggestion,
    and does not raise on user input.
    """
    if not isinstance(raw_text, str):
        return _validation_error(
            "EMPTY_TEXT",
            "Listing text is missing.",
            "Paste the listing text or upload a photo.",
        )

    cleaned = _clean_text(raw_text)
    if not cleaned:
        return _validation_error(
            "EMPTY_TEXT",
            "Listing text is empty.",
            "Paste the listing text or upload a photo.",
        )

    text_lower = cleaned.lower()
    has_keyword = _has_rental_keyword(text_lower)
    has_price = _has_price_signal(text_lower)

    # Check garbage before length: the spec's example
    # "asdfghjkl 12345 !!!" must return UNUSABLE_CONTENT, not TOO_SHORT.
    if _meaningful_ratio(cleaned) < MIN_ALNUM_RATIO:
        return _validation_error(
            "UNUSABLE_CONTENT",
            "The text consists mostly of random characters and does not look like a listing.",
            "Paste a real apartment description with a price and rental terms.",
        )
    if not has_keyword and not has_price:
        return _validation_error(
            "UNUSABLE_CONTENT",
            "The text has neither rental keywords nor a price with a currency or payment period.",
            "Add an apartment description, price, and rental terms.",
        )

    if len(cleaned) < MIN_TEXT_LENGTH:
        return _validation_error(
            "TOO_SHORT",
            f"Text is too short: {len(cleaned)} characters, minimum {MIN_TEXT_LENGTH}.",
            "Add a description, price, and rental terms.",
        )

    # Conservative truncated-text heuristic: short, no price, no terminal
    # punctuation, and the last character is a letter or digit.
    last_char = cleaned[-1]
    if (
        len(cleaned) < TRUNCATED_TEXT_LENGTH
        and not has_price
        and last_char.isalnum()
        and not _TERMINAL_RE.search(cleaned)
    ):
        return _validation_error(
            "TRUNCATED_TEXT",
            "The text looks truncated: there is no price and it ends mid-word.",
            "Paste the full listing, including the price and rental terms.",
        )

    return {
        "is_valid": True,
        "error_code": None,
        "error_message": None,
        "suggestion": None,
    }


def _detect_language(cleaned_text: str) -> str:
    """Alphabet heuristic: ru / en / ka / pl / mixed.

    Deterministic (important for R2.3) and less dependent on text length than
    langdetect on short listings.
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
    # A second script with whole phrases (>= 10 % of letters) also means two
    # languages, e.g. an English listing with Russian sentences (R2.4).
    second = max(count for script, count in counts.items() if script not in (dominant_script, "other"))
    if second / total >= 0.10:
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
    """Keep original_text byte-for-byte and return cleaned_text + language."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")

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
            "The image has too many pixels.",
            error_code="IMAGE_TOO_LARGE",
            suggestion="Upload a lower-resolution image or paste the text.",
        ) from exc
    except Exception as exc:
        raise UnsupportedFileError(
            "The file is corrupted or is not an image.",
            error_code="CORRUPTED_IMAGE",
            suggestion="Upload a PNG, JPEG, or WEBP file, or paste the text manually.",
        ) from exc

    if width <= 0 or height <= 0:
        raise UnsupportedFileError(
            "The image has invalid dimensions.",
            error_code="CORRUPTED_IMAGE",
            suggestion="Upload another image or paste the text manually.",
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise UnsupportedFileError(
            "The image has too many pixels.",
            error_code="IMAGE_TOO_LARGE",
            suggestion="Upload a lower-resolution image or paste the text.",
        )


def _validate_image_payload(
    file_bytes: bytes,
    mime_type: str,
) -> tuple[bytes, str]:
    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise UnsupportedFileError(
            "The file is missing or has an invalid format.",
            error_code="INVALID_FILE",
            suggestion="Attach a PNG, JPEG, or WEBP image.",
        )

    data = bytes(file_bytes)
    if not data:
        raise UnsupportedFileError(
            "The uploaded file is empty.",
            error_code="EMPTY_FILE",
            suggestion="Attach a PNG, JPEG, or WEBP image.",
        )

    normalized_mime = _normalize_mime_type(mime_type)
    if normalized_mime not in SUPPORTED_IMAGE_TYPES:
        raise UnsupportedFileError(
            f"Format '{mime_type or 'unknown'}' is not supported.",
            error_code="UNSUPPORTED_MIME",
            suggestion="Only PNG, JPEG, and WEBP are supported.",
        )

    settings = get_settings()
    if len(data) > settings.max_image_bytes:
        limit_mb = settings.max_image_bytes / (1024 * 1024)
        raise UnsupportedFileError(
            f"The file is too large (limit {limit_mb:.0f} MB).",
            error_code="FILE_TOO_LARGE",
            suggestion="Compress the image or paste the text manually.",
        )

    if not _magic_bytes_match(data, normalized_mime):
        raise UnsupportedFileError(
            "The file content does not match the declared image format.",
            error_code="MIME_MISMATCH",
            suggestion="Upload a real PNG, JPEG, or WEBP image.",
        )

    _verify_image(data)
    return data, normalized_mime


def _run_ocr(file_bytes: bytes, mime_type: str) -> str:
    """OCR fallback. Kept injectable so tests never require Tesseract."""
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise OCREngineUnavailableError(
            "The OCR module is not installed.",
            suggestion="Install pytesseract and Tesseract OCR, or paste the text manually.",
        ) from exc

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise OCREngineUnavailableError(
            "The Tesseract OCR engine is not installed or is unavailable.",
            suggestion=(
                "Install Tesseract OCR (https://github.com/UB-Mannheim/tesseract/wiki) "
                "or paste the listing text manually."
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
            "OCR timed out while processing the image.",
            error_code="OCR_TIMEOUT",
            suggestion="Try a smaller image or paste the text manually.",
        ) from exc
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise OCREngineUnavailableError(
            "The OCR engine could not process the image.",
            suggestion=(
                "Check the Tesseract language data "
                f"({settings.ocr_languages}) or paste the text manually."
            ),
        ) from exc

    return text or ""


def extract_text_from_image_detailed(
    file_bytes: bytes,
    mime_type: str,
) -> dict[str, str]:
    """Validate an image and read its text with the model, then OCR fallback."""
    data, normalized_mime = _validate_image_payload(file_bytes, mime_type)

    vision_error: VisionExtractionError | None = None
    try:
        vision_text = extract_text_with_vision(data, normalized_mime).strip()
    except VisionExtractionError as exc:
        vision_error = exc
    else:
        if len(vision_text) >= 3:
            return {"text": vision_text, "source": "vision_model"}

    try:
        ocr_text = _run_ocr(data, normalized_mime).strip()
    except OCREngineUnavailableError as exc:
        if vision_error is not None:
            raise OCREngineUnavailableError(
                "Neither the vision model nor the OCR engine could read the image.",
                suggestion=(
                    "Configure a multimodal VISION_MODEL or install Tesseract OCR, "
                    "or paste the listing text manually."
                ),
            ) from exc
        raise

    if len(ocr_text) < 3:
        raise OCRExtractionError(
            "No text could be recognized in the image.",
            suggestion="Upload a sharper photo or paste the text manually.",
        )
    return {"text": ocr_text, "source": "ocr"}


def extract_text_from_image(file_bytes: bytes, mime_type: str) -> str:
    """Validate the file and return recognized listing text.

    Raises UnsupportedFileError for unsupported/corrupted files,
    OCREngineUnavailableError when neither the model nor OCR is available, and
    OCRExtractionError when no text is found. Never returns mock text.
    """
    return extract_text_from_image_detailed(file_bytes, mime_type)["text"]
