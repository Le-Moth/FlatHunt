from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.services import input_cleaner
from backend.services.input_cleaner import (
    OCRExtractionError,
    UnsupportedFileError,
    extract_text_from_image,
    normalize_listing_text,
    validate_raw_listing,
)

VALID_EN = (
    "Bright 2-bedroom apartment for rent in Tbilisi, Vake district. "
    "1200 GEL per month, utilities paid separately, deposit 1 month. "
    "Balcony, internet, near the metro."
)

# Russian-language sample: used only to check that Russian listings are still
# recognised (many Tbilisi listings are in Russian). The UI itself is English.
VALID_RU = (
    "Сдаётся светлая 2-комнатная квартира в Тбилиси, район Ваке. "
    "1200 GEL в месяц, коммунальные платежи отдельно, залог 1 месяц. "
    "Есть балкон, интернет, рядом метро."
)


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (12, 12), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_empty_string_is_rejected():
    result = validate_raw_listing("")
    assert result["is_valid"] is False
    assert result["error_code"] == "EMPTY_TEXT"
    assert result["suggestion"]


def test_whitespace_only_is_rejected():
    result = validate_raw_listing("   \n\t  ")
    assert result["is_valid"] is False
    assert result["error_code"] == "EMPTY_TEXT"


def test_ten_characters_with_keyword_is_too_short():
    result = validate_raw_listing("Apartment")
    assert result["is_valid"] is False
    assert result["error_code"] == "TOO_SHORT"


def test_random_garbage_is_unusable():
    result = validate_raw_listing("asdfghjkl 12345 !!!")
    assert result["is_valid"] is False
    assert result["error_code"] == "UNUSABLE_CONTENT"


def test_valid_listing_passes():
    result = validate_raw_listing(VALID_EN)
    assert result == {
        "is_valid": True,
        "error_code": None,
        "error_message": None,
        "suggestion": None,
    }


def test_truncated_listing_without_price_is_rejected():
    result = validate_raw_listing("Apartment for rent near the metro in the centre")
    assert result["is_valid"] is False
    assert result["error_code"] == "TRUNCATED_TEXT"


@pytest.mark.parametrize(
    ("text", "expected_language"),
    [
        (VALID_RU, "ru"),
        (
            "Sunny 2-bedroom apartment for rent in Tbilisi. "
            "1200 GEL per month, deposit required.",
            "en",
        ),
        (
            "ქირავდება ბინა თბილისში. 1200 ლარი თვეში, დეპოზიტი ერთი თვე.",
            "ka",
        ),
        (
            "Wynajmę mieszkanie w centrum. 2500 zł miesięcznie, kaucja 2500 zł.",
            "pl",
        ),
        ("Сдаётся apartment 1200 GEL", "mixed"),
    ],
)
def test_language_detection(text: str, expected_language: str):
    result = normalize_listing_text(text)
    assert result["detected_language"] == expected_language


def test_normalization_strips_html_and_scripts_but_keeps_original():
    raw = (
        "<p>Apartment&nbsp;for rent</p>\r\n\r\n\r\n"
        "<script>alert('x')</script><b>1200 GEL</b>"
    )

    result = normalize_listing_text(raw)

    assert result["original_text"] == raw
    cleaned = result["cleaned_text"]
    assert "<" not in cleaned
    assert "alert" not in cleaned
    assert "Apartment for rent" in cleaned
    assert "1200 GEL" in cleaned
    assert "\n\n\n" not in cleaned


def test_normalization_removes_invisible_characters():
    raw = "Apartment\u200b for rent\u00ad, 1200\u2060 GEL per month."
    cleaned = normalize_listing_text(raw)["cleaned_text"]

    for char in ("\u200b", "\u00ad", "\u2060"):
        assert char not in cleaned
    assert "Apartment for rent, 1200 GEL per month." in cleaned


def test_normalize_requires_string():
    with pytest.raises(TypeError):
        normalize_listing_text(None)  # type: ignore[arg-type]


def test_image_rejects_unsupported_mime():
    with pytest.raises(UnsupportedFileError) as error:
        extract_text_from_image(b"hello", "text/plain")

    assert error.value.error_code == "UNSUPPORTED_MIME"
    assert error.value.suggestion


def test_image_rejects_zip_disguised_as_png():
    with pytest.raises(UnsupportedFileError) as error:
        extract_text_from_image(b"PK\x03\x04" + b"0" * 100, "image/png")

    assert error.value.error_code == "MIME_MISMATCH"


def test_image_rejects_executable():
    with pytest.raises(UnsupportedFileError) as error:
        extract_text_from_image(b"MZ" + b"\x00" * 100, "application/x-msdownload")

    assert error.value.error_code == "UNSUPPORTED_MIME"


def test_image_rejects_corrupted_png():
    with pytest.raises(UnsupportedFileError) as error:
        extract_text_from_image(b"\x89PNG\r\n\x1a\n" + b"garbage" * 10, "image/png")

    assert error.value.error_code == "CORRUPTED_IMAGE"


def test_image_rejects_empty_file():
    with pytest.raises(UnsupportedFileError) as error:
        extract_text_from_image(b"", "image/png")

    assert error.value.error_code == "EMPTY_FILE"


def test_image_rejects_too_large_file(monkeypatch):
    monkeypatch.setattr(
        input_cleaner,
        "get_settings",
        lambda: SimpleNamespace(max_image_bytes=5),
    )

    with pytest.raises(UnsupportedFileError) as error:
        extract_text_from_image(_png_bytes(), "image/png")

    assert error.value.error_code == "FILE_TOO_LARGE"


def test_valid_png_returns_ocr_text(monkeypatch):
    monkeypatch.setattr(
        input_cleaner,
        "_run_ocr",
        lambda _data, _mime: f"  {VALID_EN}  ",
    )

    assert extract_text_from_image(_png_bytes(), "image/png") == VALID_EN


def test_valid_jpeg_returns_ocr_text(monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (12, 12), "white").save(buffer, format="JPEG")
    monkeypatch.setattr(input_cleaner, "_run_ocr", lambda _data, _mime: VALID_EN)

    assert extract_text_from_image(buffer.getvalue(), "image/jpeg") == VALID_EN


def test_valid_png_without_recognized_text(monkeypatch):
    monkeypatch.setattr(input_cleaner, "_run_ocr", lambda _data, _mime: "   ")

    with pytest.raises(OCRExtractionError) as error:
        extract_text_from_image(_png_bytes(), "image/png")

    assert error.value.error_code == "OCR_NO_TEXT"


def test_english_listing_with_russian_sentences_is_mixed():
    text = (
        "ЦЕНА 900 GEL в месяц! Cozy 1-bedroom in Vera, renovated. "
        "Price: 950 GEL per month, utilities paid separately. Без договора."
    )
    assert normalize_listing_text(text)["detected_language"] == "mixed"


def test_one_foreign_word_does_not_make_mixed():
    text = (
        "Bright 2-bedroom apartment for rent in Vake, 1200 GEL per month, utilities included. "
        "Refundable deposit one month, written lease, balcony and new kitchen. Тбилиси."
    )
    assert normalize_listing_text(text)["detected_language"] == "en"
