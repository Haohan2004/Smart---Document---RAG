"""
Kiểm thử OCR trong loader. Fixture được sinh ngay trong test, không cần file nhị phân.

Chạy từ thư mục gốc của dự án:  python -m pytest tests/test_ocr.py
Test dùng chữ không dấu để đạt kết quả như nhau dù đã cài gói `vie` hay chưa.
"""
import io
import shutil
import zipfile

import pytest
from PIL import Image, ImageDraw, ImageFont

from src import loader
from src.ocr import (
    OCRUnavailableError,
    _clean_text,
    _is_meaningful_ocr_text,
    _preprocess,
)

pytestmark = pytest.mark.skipif(
    shutil.which("tesseract") is None or shutil.which("pdftoppm") is None,
    reason="Cần cài Tesseract và Poppler để chạy test OCR.",
)

SCAN_LINES = ["Invoice number 12345", "Total amount 678 dollars"]
TEXT_PAGE = "This page has a real text layer and should never need OCR at all."


def _scan_image(lines=SCAN_LINES) -> Image.Image:
    image = Image.new("RGB", (1400, 400), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=56)
    for i, line in enumerate(lines):
        draw.text((60, 60 + i * 120), line, fill="black", font=font)
    return image


def _to_bytes(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, resolution=200)
    return buffer.getvalue()


def _text_pdf() -> bytes:
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 750, TEXT_PAGE)
    pdf.save()
    return buffer.getvalue()


def _mixed_pdf() -> bytes:
    """Trang 1 có text layer, trang 2 là ảnh scan."""
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    for data in (_text_pdf(), _to_bytes(_scan_image(), "PDF")):
        writer.append(pypdf.PdfReader(io.BytesIO(data)))
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _all_text(chunks) -> str:
    return " ".join(c.page_content for c in chunks).lower()


def test_png_image_is_ocrd():
    chunks = loader.load_and_chunk_document("scan.png", _to_bytes(_scan_image(), "PNG"))

    assert "invoice" in _all_text(chunks) and "12345" in _all_text(chunks)
    assert all(c.metadata["ocr"] is True for c in chunks)
    assert chunks[0].metadata["file_type"] == "png"
    assert chunks[0].metadata["page_label"] == "1"


def test_scanned_pdf_is_ocrd():
    chunks = loader.load_and_chunk_document("scan.pdf", _to_bytes(_scan_image(), "PDF"))

    assert "invoice" in _all_text(chunks) and "12345" in _all_text(chunks)
    assert all(c.metadata["ocr"] is True for c in chunks)
    assert chunks[0].metadata["page_label"] == "1"


def test_pdf_with_text_layer_skips_ocr(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("OCR không được chạy với PDF đã có text")

    monkeypatch.setattr(loader, "ocr_pdf_pages", fail)
    chunks = loader.load_and_chunk_document("text.pdf", _text_pdf())

    assert "real text layer" in _all_text(chunks)
    assert all(c.metadata["ocr"] is False for c in chunks)


def test_mixed_pdf_only_ocrs_scanned_page():
    chunks = loader.load_and_chunk_document("mixed.pdf", _mixed_pdf())
    by_page = {c.metadata["page_label"]: c for c in chunks}

    assert by_page["1"].metadata["ocr"] is False
    assert "real text layer" in by_page["1"].page_content.lower()
    assert by_page["2"].metadata["ocr"] is True
    assert "invoice" in by_page["2"].page_content.lower()


def test_vietnamese_image_keeps_diacritics():
    pytesseract = pytest.importorskip("pytesseract")
    if "vie" not in pytesseract.get_languages(config=""):
        pytest.skip("Chưa cài gói ngôn ngữ tiếng Việt cho Tesseract.")

    font = None
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(name, 52)
            break
        except OSError:
            continue
    if font is None:
        pytest.skip("Không tìm thấy font hỗ trợ tiếng Việt để tạo ảnh test.")

    image = Image.new("RGB", (1800, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.text((50, 50), "Hợp đồng thuê nhà số 2026", fill="black", font=font)
    draw.text((50, 160), "Người đại diện: Nguyễn Văn An", fill="black", font=font)

    chunks = loader.load_and_chunk_document("hd.png", _to_bytes(image, "PNG"))
    text = _all_text(chunks)

    assert "hợp đồng" in text and "nguyễn văn an" in text
    assert chunks[0].metadata["ocr_lang"] == "vie+eng"


def test_corrupt_image_raises_value_error():
    with pytest.raises(ValueError, match="ảnh"):
        loader.load_and_chunk_document("broken.png", b"this is not an image")


def test_unsupported_extension_raises_value_error():
    with pytest.raises(ValueError, match="Chỉ hỗ trợ"):
        loader.load_and_chunk_document("notes.xyz", b"data")


def test_missing_tesseract_gives_clear_errors_but_text_pdf_still_works(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OCRUnavailableError("Chưa cài Tesseract OCR.")

    monkeypatch.setattr(loader, "resolve_languages", unavailable)

    with pytest.raises(ValueError, match="Tesseract"):
        loader.load_and_chunk_document("scan.png", _to_bytes(_scan_image(), "PNG"))

    with pytest.raises(ValueError, match="scan"):
        loader.load_and_chunk_document("scan.pdf", _to_bytes(_scan_image(), "PDF"))

    chunks = loader.load_and_chunk_document("text.pdf", _text_pdf())
    assert "real text layer" in _all_text(chunks)


def _pdf_with_text_and_embedded_image() -> bytes:
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    ImageReader = pytest.importorskip("reportlab.lib.utils").ImageReader
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 750, TEXT_PAGE)
    pdf.drawImage(ImageReader(_scan_image()), 72, 420, width=420, height=120)
    pdf.save()
    return buffer.getvalue()


def _minimal_docx(body_text: str, media_images: dict) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(
            "word/document.xml",
            (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                f"<w:body><w:p><w:r><w:t>{body_text}</w:t></w:r></w:p></w:body>"
                "</w:document>"
            ),
        )
        for name, data in media_images.items():
            zf.writestr(f"word/media/{name}", data)
    return buffer.getvalue()


def test_pdf_with_text_and_embedded_image_ocrs_image():
    chunks = loader.load_and_chunk_document(
        "mixed_page.pdf", _pdf_with_text_and_embedded_image()
    )
    text = _all_text(chunks)

    assert "real text layer" in text
    assert "invoice" in text and "12345" in text
    assert any(c.metadata["ocr"] is True for c in chunks)


def test_docx_with_text_and_embedded_image_ocrs_image():
    docx_bytes = _minimal_docx(
        "Contract body text here.",
        {
            "image1.png": _to_bytes(_scan_image(), "PNG"),
            "tiny_icon.png": _to_bytes(Image.new("RGB", (32, 32), "white"), "PNG"),
        },
    )
    chunks = loader.load_and_chunk_document("contract.docx", docx_bytes)
    text = _all_text(chunks)

    assert "contract body text here" in text
    assert "invoice" in text and "12345" in text
    assert any(c.metadata["ocr"] is False for c in chunks)
    assert any(c.metadata["ocr"] is True for c in chunks)


def test_gibberish_filter_rejects_graphic_noise_but_keeps_real_text():
    noise = (
        "_.......... BYAU AO \\\n\nSO 0\n\n"
        "riers: | UO | UN WU UNS U LU Me, © 2 8 8 Op 8 co yo 9 eo 2 oo oo oo oo | i\n\n"
        "tg fe ` ee ee we ee ew ee es. - ¬-. - — c - - - --- - ao\n\n"
        "Be ee đa aAA. ``-<- ."
    )
    assert _is_meaningful_ocr_text(noise) is False
    assert _is_meaningful_ocr_text("Hợp đồng thuê nhà số 2026") is True
    assert _is_meaningful_ocr_text("Invoice number 12345") is True


def test_preprocess_inverts_dark_or_colored_background():
    from PIL import ImageDraw

    blue_slide = Image.new("RGB", (400, 200), (90, 100, 220))
    ImageDraw.Draw(blue_slide).rectangle((50, 50, 150, 100), fill="white")
    processed = _preprocess(blue_slide)
    assert processed.getpixel((10, 10)) > 200
    assert processed.getpixel((200, 150)) < 50


def test_clean_text_normalizes_bullet_m_and_symbol_lines():
    raw = "m Xác định rõ. m Noi “No” một cách duyên dang.\n---\nmột hai ba"
    cleaned = _clean_text(raw)
    assert cleaned == "- Xác định rõ.\n- Noi “No” một cách duyên dang.\nmột hai ba"
