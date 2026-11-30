"""
OCR cho tài liệu dạng scan và file ảnh, dùng Tesseract.

Yêu cầu hệ thống (ngoài các gói pip trong requirements.txt):
  - Tesseract OCR, kèm gói ngôn ngữ tiếng Việt (`vie`).
  - Poppler (pdf2image cần `pdftoppm` để chuyển trang PDF thành ảnh).

Cấu hình qua biến môi trường (tùy chọn):
  - OCR_LANGS: ngôn ngữ OCR, mặc định "vie+eng".
  - OCR_DPI:   độ phân giải khi chuyển trang PDF thành ảnh, mặc định 300.
"""
import io
import logging
import os
import re
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from pdf2image.exceptions import PDFInfoNotInstalledError
from PIL import Image, ImageOps, ImageSequence, ImageStat

logger = logging.getLogger("SmartDocAI")

OCR_LANGS = os.getenv("OCR_LANGS", "vie+eng")
OCR_DPI = int(os.getenv("OCR_DPI", "300"))

# Trang PDF có ít ký tự hơn ngưỡng này được coi là trang scan và sẽ đưa qua OCR.
MIN_TEXT_CHARS_PER_PAGE = 20

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Ảnh có cạnh dài nhỏ hơn mức này sẽ được phóng to để Tesseract đọc tốt hơn.
_MIN_LONG_EDGE = 1500

# Bỏ qua ảnh nhúng quá nhỏ (icon, logo, đường kẻ trang trí) để tiết kiệm CPU và tránh nhiễu.
_MIN_EMBEDDED_IMAGE_PX = 100
_MIN_PDF_IMAGE_PT = 50

_warned_missing_langs = set()


class OCRUnavailableError(RuntimeError):
    """Tesseract hoặc Poppler chưa được cài trên máy."""


@lru_cache(maxsize=1)
def _installed_languages() -> frozenset:
    try:
        return frozenset(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Chưa cài Tesseract OCR nên không đọc được tài liệu scan/ảnh. "
            "Xem phần cài đặt OCR trong README."
        ) from exc


def resolve_languages(requested: str = OCR_LANGS) -> str:
    """
    Trả về chuỗi ngôn ngữ Tesseract thực sự dùng được (ví dụ "vie+eng").
    Gói ngôn ngữ nào chưa cài sẽ bị bỏ qua kèm cảnh báo; nếu không còn gói nào
    thì dùng "eng".
    """
    installed = _installed_languages()
    wanted = [lang for lang in requested.split("+") if lang]
    usable = [lang for lang in wanted if lang in installed]

    missing = [lang for lang in wanted if lang not in installed]
    new_missing = [lang for lang in missing if lang not in _warned_missing_langs]
    if new_missing:
        _warned_missing_langs.update(new_missing)
        logger.warning(
            f"OCR: chưa cài gói ngôn ngữ Tesseract: {', '.join(new_missing)}. "
            "Kết quả với văn bản tiếng Việt sẽ kém chính xác."
        )

    if not usable:
        if "eng" not in installed:
            raise OCRUnavailableError(
                "Tesseract chưa có gói ngôn ngữ nào phù hợp (cần `vie` hoặc `eng`)."
            )
        usable = ["eng"]

    return "+".join(usable)


def _preprocess(image: Image.Image) -> Image.Image:
    """Chuẩn hóa ảnh trước khi OCR: xoay đúng chiều, nền trắng, xám, tương phản."""
    image = ImageOps.exif_transpose(image)

    # Ảnh có kênh trong suốt: đặt lên nền trắng, tránh nền đen làm hỏng OCR.
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)

    gray = ImageOps.grayscale(image)

    # Nền tối hoặc nền màu chữ trắng: đảo ngược để thành chữ tối trên nền sáng cho Tesseract.
    if ImageStat.Stat(gray).median[0] < 128:
        gray = ImageOps.invert(gray)

    if max(gray.size) < _MIN_LONG_EDGE:
        gray = gray.resize((gray.width * 2, gray.height * 2), Image.LANCZOS)

    return ImageOps.autocontrast(gray)


def _clean_text(text: str) -> str:
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]{2,}", " ", raw_line).strip()
        # Bỏ các dòng chỉ toàn ký tự/dấu câu rời rạc do viền hoặc hình khối.
        if line and not re.search(r"[^\W_]", line):
            continue
        lines.append(line)

    cleaned = "\n".join(lines).strip()
    # Chuẩn hóa ký hiệu bullet vuông (■) bị Tesseract đọc nhầm thành "m ".
    cleaned = re.sub(
        r"(^|\.\s+)m\s+(?=[A-ZÀ-ỸĐ])",
        lambda match: "- " if match.group(1) == "" else ".\n- ",
        cleaned,
        flags=re.MULTILINE,
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _is_meaningful_ocr_text(text: str) -> bool:
    """Lọc bỏ kết quả OCR nhiễu từ ảnh trang trí, đường kẻ hoặc biểu đồ."""
    if not text:
        return False

    tokens = text.split()
    if not tokens:
        return False

    cleaned_tokens = [re.sub(r"[\W_]+", "", t) for t in tokens]
    alnum_chars = sum(len(ct) for ct in cleaned_tokens)
    non_ws_chars = sum(len(t) for t in tokens)

    if alnum_chars < 4 or (alnum_chars / non_ws_chars) < 0.45:
        return False

    long_tokens = sum(1 for ct in cleaned_tokens if len(ct) >= 3)
    tiny_or_punct = sum(1 for ct in cleaned_tokens if len(ct) <= 1)

    if len(tokens) >= 6 and (
        (long_tokens / len(tokens)) < 0.20
        or (tiny_or_punct / len(tokens)) > 0.55
    ):
        return False

    if long_tokens == 0 and alnum_chars < 6:
        return False

    return True


def ocr_image(image: Image.Image, langs: Optional[str] = None) -> str:
    """OCR một ảnh PIL và trả về văn bản đã làm sạch."""
    langs = langs or resolve_languages()
    try:
        text = pytesseract.image_to_string(_preprocess(image), lang=langs)
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Chưa cài Tesseract OCR nên không đọc được tài liệu scan/ảnh. "
            "Xem phần cài đặt OCR trong README."
        ) from exc
    cleaned = _clean_text(text)
    return cleaned if _is_meaningful_ocr_text(cleaned) else ""


def ocr_image_bytes(content: bytes, langs: Optional[str] = None) -> List[Tuple[int, str]]:
    """
    OCR file ảnh (PNG, JPG, TIFF, BMP, WEBP). TIFF nhiều khung được xử lý từng khung.

    Trả về danh sách (chỉ_số_trang, văn_bản) cho các khung có chữ.
    Ném ValueError nếu file không phải ảnh hợp lệ.
    """
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("File ảnh không hợp lệ hoặc bị hỏng.") from exc

    langs = langs or resolve_languages()
    results = []
    with image:
        for index, frame in enumerate(ImageSequence.Iterator(image)):
            text = ocr_image(frame.copy(), langs)
            if text:
                results.append((index, text))
    return results


def ocr_pdf_pages(
    pdf_path: str,
    page_indexes: List[int],
    langs: Optional[str] = None,
    dpi: int = OCR_DPI,
) -> Dict[int, str]:
    """
    OCR các trang được chọn (chỉ số bắt đầu từ 0) của một file PDF trên đĩa.

    Từng trang được chuyển thành ảnh riêng để không giữ cả tài liệu trong RAM.
    Trả về {chỉ_số_trang: văn_bản} cho các trang OCR ra được chữ; trang lỗi
    hoặc trống bị bỏ qua.
    """
    langs = langs or resolve_languages()
    results = {}

    for page_index in page_indexes:
        try:
            images = convert_from_path(
                pdf_path,
                dpi=dpi,
                first_page=page_index + 1,
                last_page=page_index + 1,
            )
        except PDFInfoNotInstalledError as exc:
            raise OCRUnavailableError(
                "Chưa cài Poppler nên không chuyển được trang PDF thành ảnh để OCR. "
                "Xem phần cài đặt OCR trong README."
            ) from exc
        except Exception as exc:
            logger.warning(f"OCR: không chuyển được trang {page_index + 1}: {exc}")
            continue

        if not images:
            continue

        text = ocr_image(images[0], langs)
        if text:
            results[page_index] = text

    return results


def ocr_pdf_embedded_images(
    pdf_path: str,
    page_indexes: List[int],
    langs: Optional[str] = None,
    dpi: int = OCR_DPI,
) -> Dict[int, str]:
    """
    OCR các ảnh nhúng nằm trên những trang PDF đã có sẵn text.

    Chỉ cắt vùng ảnh (bỏ qua ảnh quá nhỏ) thay vì OCR lại cả trang.
    Trả về {chỉ_số_trang: văn_bản_gộp_từ_ảnh}.
    """
    if not page_indexes:
        return {}

    results: Dict[int, str] = {}

    with pdfplumber.open(pdf_path) as pdf:
        for page_index in page_indexes:
            if page_index < 0 or page_index >= len(pdf.pages):
                continue

            page = pdf.pages[page_index]
            if not page.images:
                continue

            page_texts: List[str] = []
            for img_info in page.images:
                x0 = max(0.0, float(img_info.get("x0", 0.0)))
                top = max(0.0, float(img_info.get("top", 0.0)))
                x1 = min(float(page.width), float(img_info.get("x1", 0.0)))
                bottom = min(float(page.height), float(img_info.get("bottom", 0.0)))

                if (x1 - x0) < _MIN_PDF_IMAGE_PT or (bottom - top) < _MIN_PDF_IMAGE_PT:
                    continue

                try:
                    cropped = page.crop((x0, top, x1, bottom))
                    rendered = cropped.to_image(resolution=dpi).original
                except Exception as exc:
                    logger.warning(
                        f"OCR: không cắt được ảnh nhúng ở trang {page_index + 1}: {exc}"
                    )
                    continue

                if (
                    rendered.width < _MIN_EMBEDDED_IMAGE_PX
                    or rendered.height < _MIN_EMBEDDED_IMAGE_PX
                ):
                    continue

                langs = langs or resolve_languages()
                text = ocr_image(rendered, langs)
                if text:
                    page_texts.append(text)

            if page_texts:
                results[page_index] = "\n\n".join(page_texts)

    return results


def ocr_docx_images(docx_path: str, langs: Optional[str] = None) -> List[str]:
    """
    Trích xuất và OCR các ảnh nhúng trong file DOCX (thư mục word/media/).

    Bỏ qua ảnh quá nhỏ (icon/logo) hoặc định dạng không phải ảnh raster.
    """
    texts: List[str] = []

    with zipfile.ZipFile(docx_path, "r") as archive:
        media_names = sorted(
            name
            for name in archive.namelist()
            if name.startswith("word/media/")
            and Path(name).suffix.lower() in IMAGE_EXTENSIONS
        )
        for name in media_names:
            try:
                content = archive.read(name)
                image = Image.open(io.BytesIO(content))
                image.load()
            except (OSError, Image.DecompressionBombError, zipfile.BadZipFile):
                continue

            with image:
                if (
                    image.width < _MIN_EMBEDDED_IMAGE_PX
                    or image.height < _MIN_EMBEDDED_IMAGE_PX
                ):
                    continue
                for frame in ImageSequence.Iterator(image):
                    langs = langs or resolve_languages()
                    text = ocr_image(frame.copy(), langs)
                    if text:
                        texts.append(text)

    return texts
