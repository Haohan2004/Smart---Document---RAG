import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import List, Optional, Tuple, Union, Any
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PDFPlumberLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ocr import (
    IMAGE_EXTENSIONS,
    MIN_TEXT_CHARS_PER_PAGE,
    OCRUnavailableError,
    ocr_docx_images,
    ocr_image_bytes,
    ocr_pdf_embedded_images,
    ocr_pdf_pages,
    resolve_languages,
)

logger = logging.getLogger("SmartDocAI")

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
SUPPORTED_EXTENSIONS = {".pdf", ".docx"} | IMAGE_EXTENSIONS
SUPPORTED_FORMATS_TEXT = "PDF, DOCX hoặc ảnh (PNG, JPG, TIFF, BMP, WEBP)"


def _load_pdf(temp_path: str) -> Tuple[List[Document], Optional[str]]:
    """
    Đọc PDF bằng PDFPlumber; các trang gần như không có chữ (thường là trang
    scan) được OCR cả trang, và các trang đã có chữ nhưng chứa ảnh nhúng sẽ
    được OCR bổ sung phần ảnh.

    Trả về (danh sách trang, lỗi OCR nếu có). Lỗi OCR không làm hỏng việc đọc
    các trang đã có sẵn text.
    """
    pages = PDFPlumberLoader(temp_path).load()
    for doc in pages:
        doc.metadata["ocr"] = False

    needs_full_ocr = []
    text_pages = []
    for doc in pages:
        page_index = doc.metadata.get("page")
        if not isinstance(page_index, int):
            continue
        if len(doc.page_content.strip()) < MIN_TEXT_CHARS_PER_PAGE:
            needs_full_ocr.append(page_index)
        else:
            text_pages.append(page_index)

    ocr_error = None
    ocr_lang = None

    if needs_full_ocr:
        logger.info(
            f"OCR: {len(needs_full_ocr)}/{len(pages)} trang PDF không có text, chuyển sang OCR."
        )
        try:
            ocr_lang = resolve_languages()
            ocr_texts = ocr_pdf_pages(temp_path, needs_full_ocr, langs=ocr_lang)
        except OCRUnavailableError as exc:
            logger.warning(f"Bỏ qua OCR trang scan PDF: {exc}")
            ocr_error = str(exc)
        else:
            for doc in pages:
                text = ocr_texts.get(doc.metadata.get("page"))
                if text and len(text) > len(doc.page_content.strip()):
                    doc.page_content = text
                    doc.metadata["ocr"] = True
                    doc.metadata["ocr_lang"] = ocr_lang

    if text_pages and ocr_error is None:
        try:
            embedded_texts = ocr_pdf_embedded_images(
                temp_path, text_pages, langs=ocr_lang
            )
        except OCRUnavailableError as exc:
            logger.warning(f"Bỏ qua OCR ảnh nhúng trong PDF: {exc}")
            ocr_error = str(exc)
        else:
            if embedded_texts:
                ocr_lang = ocr_lang or resolve_languages()
            for doc in pages:
                img_text = embedded_texts.get(doc.metadata.get("page"))
                if img_text:
                    doc.page_content = doc.page_content.rstrip() + "\n\n" + img_text
                    doc.metadata["ocr"] = True
                    doc.metadata["ocr_lang"] = ocr_lang

    return pages, ocr_error


def _load_docx(temp_path: str) -> Tuple[List[Document], Optional[str]]:
    """Đọc văn bản DOCX và OCR thêm các ảnh nhúng trong word/media/."""
    documents = Docx2txtLoader(temp_path).load()
    for doc in documents:
        doc.metadata["ocr"] = False

    try:
        image_texts = ocr_docx_images(temp_path)
    except OCRUnavailableError as exc:
        logger.warning(f"Bỏ qua OCR ảnh nhúng trong DOCX: {exc}")
        return documents, str(exc)

    if image_texts:
        ocr_lang = resolve_languages()
        for text in image_texts:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"ocr": True, "ocr_lang": ocr_lang},
                )
            )

    return documents, None


def _load_image(content: bytes) -> List[Document]:
    """OCR file ảnh; mỗi khung ảnh (TIFF nhiều trang) thành một Document."""
    try:
        ocr_lang = resolve_languages()
        results = ocr_image_bytes(content, langs=ocr_lang)
    except OCRUnavailableError as exc:
        raise ValueError(str(exc)) from exc

    return [
        Document(
            page_content=text,
            metadata={"page": index, "ocr": True, "ocr_lang": ocr_lang},
        )
        for index, text in results
    ]

# Giá trị cấu hình mặc định cho chunking (có thể đọc từ biến môi trường nếu có)
DEFAULT_CHUNK_SIZE = int(os.getenv("DEFAULT_CHUNK_SIZE", 1000))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", 100))


def load_and_chunk_document(
    filename: str,
    content: bytes,
    chunk_size: int = 1500,
    chunk_overlap: int = 200,
) -> List[Document]:
    """
    Nhận file PDF/DOCX/ảnh (tên file + bytes nội dung), kiểm tra tính hợp lệ,
    trích xuất nội dung (OCR cho trang scan và file ảnh), gắn metadata và cắt
    thành các chunks.

    Metadata bao gồm:
      - file_name: tên file
      - file_type: loại file (pdf hoặc docx)
      - uploaded_at: thời gian upload (ISO UTC)
      - chunk_index: thứ tự chunk trong file

    Nếu chunk_size hoặc chunk_overlap không được truyền (None),
    hàm sẽ sử dụng giá trị cấu hình mặc định (DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP).

    Trả về: danh sách các chunks (list[Document]).
    """
    if chunk_size is None:
        chunk_size = DEFAULT_CHUNK_SIZE

    if chunk_overlap is None:
        chunk_overlap = DEFAULT_CHUNK_OVERLAP

    # 1. Kiểm tra tham số chunking
    if chunk_size <= 0:
        raise ValueError("chunk_size phải lớn hơn 0.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap phải >= 0 và nhỏ hơn chunk_size.")

    # 2. Kiểm tra tính hợp lệ của file
    if not filename:
        raise ValueError("Vui lòng chọn một file.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Chỉ hỗ trợ file {SUPPORTED_FORMATS_TEXT}.")

    if not content:
        raise ValueError(f"File đang trống (file: {filename}).")

    if len(content) > MAX_FILE_SIZE:
        raise ValueError(f"Dung lượng file không được vượt quá 50 MB (file: {filename}).")

    if extension == ".pdf" and not content.startswith(b"%PDF-"):
        raise ValueError(f"File không có định dạng PDF hợp lệ (file: {filename}).")

    if extension == ".docx" and not content.startswith(b"PK"):
        raise ValueError(f"File không có định dạng DOCX hợp lệ (file: {filename}).")

    is_image = extension in IMAGE_EXTENSIONS
    has_pages = extension == ".pdf" or is_image

    # 3. Trích xuất văn bản qua file tạm
    temp_path = None
    try:
        with NamedTemporaryFile(suffix=extension, delete=False) as temp_file:
            temp_file.write(content)
            temp_path = temp_file.name

        ocr_error = None
        if extension == ".pdf":
            documents, ocr_error = _load_pdf(temp_path)
        elif is_image:
            documents = _load_image(content)
        else:
            documents, ocr_error = _load_docx(temp_path)

        documents = [
            doc
            for doc in documents
            if doc.page_content.strip()
        ]

        if not documents:
            if ocr_error:
                raise ValueError(
                    "Tài liệu có vẻ là bản scan nhưng không thể OCR. " + ocr_error
                )
            raise ValueError(
                f"Không trích xuất được văn bản từ file {filename}. "
                "Tài liệu có thể rỗng hoặc không chứa văn bản đọc được."
            )

        file_name = Path(filename).name
        file_type = extension.lstrip(".")
        uploaded_at = datetime.now(timezone.utc).isoformat()

        # Gắn metadata cho từng Document
        for doc in documents:
            doc.metadata["source"] = file_name
            doc.metadata.pop("file_path", None)
            doc.metadata["file_type"] = extension.lstrip(".")
            doc.metadata["file_name"] = file_name
            doc.metadata["file_type"] = file_type
            doc.metadata["uploaded_at"] = uploaded_at
            doc.metadata["source"] = file_name

            if has_pages:
                page_index = doc.metadata.get("page")
                if isinstance(page_index, int):
                    doc.metadata["page_label"] = str(page_index + 1)
            # DOCX không có thông tin phân trang cố định.
        # 4. Cắt thành các chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

        chunks = splitter.split_documents(documents)
        per_page_counts = {}
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index
            chunk.metadata["file_name"] = file_name
            chunk.metadata["file_type"] = file_type
            chunk.metadata["uploaded_at"] = uploaded_at
            chunk.metadata["source"] = file_name
            if has_pages and isinstance(chunk.metadata.get("page"), int):
                page_index = chunk.metadata["page"]
                chunk.metadata["page_chunk_index"] = per_page_counts.get(page_index, 0)
                per_page_counts[page_index] = chunk.metadata["page_chunk_index"] + 1

        return chunks

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

def load_and_chunk_documents(
    files: List[Union[Tuple[str, bytes], Any]],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    Load và chunk nhiều file cùng 1 lúc.

    Tham số:
      files: Danh sách các file. Hỗ trợ 2 định dạng:
        1. Tuple (filename, content_bytes)
        2. Streamlit UploadedFile object (có thuộc tính .name và .getvalue())
      chunk_size: Kích thước chunk (None = dùng mặc định)
      chunk_overlap: Độ gối đầu chunk (None = dùng mặc định)

    Gắn metadata cho từng chunk gồm:
      - file_name: Tên file
      - file_type: Loại file (pdf, docx hoặc đuôi ảnh như png, jpg)
      - uploaded_at: Ngày giờ upload (ISO format)
      - chunk_index: Thứ tự chunk trong từng file
      - ocr: True nếu nội dung của trang được lấy bằng OCR

    Trả về: danh sách gộp tất cả chunks (List[Document]).
    """
    if not files:
        return []

    all_chunks = []

    for item in files:
        # Hỗ trợ cả Streamlit UploadedFile và tuple (filename, content)
        if isinstance(item, tuple) and len(item) == 2:
            fname, fbytes = item
        elif hasattr(item, "name") and hasattr(item, "getvalue"):
            fname = item.name
            fbytes = item.getvalue()
        elif hasattr(item, "name") and hasattr(item, "read"):
            fname = item.name
            fbytes = item.read()
        else:
            raise ValueError(
                "Định dạng phần tử trong 'files' không hợp lệ. "
                "Cần tuple (filename, bytes) hoặc đối tượng UploadedFile."
            )

        chunks = load_and_chunk_document(
            filename=fname,
            content=fbytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)

    return all_chunks
