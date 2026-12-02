# Smart---Document---RAG

Hỏi đáp tài liệu bằng RAG, chạy cục bộ. Hỗ trợ file PDF, DOCX và ảnh (PNG, JPG, TIFF, BMP, WEBP).

## Advanced RAG (Self-RAG)

The chat chain rewrites follow-up questions using recent conversation history, decomposes
the rewritten query into up to three retrieval hops, and gathers unique document chunks
across those searches. After drafting an answer, the LLM scores how well it is supported
by the retrieved context. Answers scoring below 75 are revised once and scored again.
The displayed confidence is an LLM-estimated evidence-support score, not a calibrated
probability of factual correctness.

## OCR cho tài liệu scan

Trang PDF không có lớp text (bản scan) và file ảnh được đọc bằng Tesseract OCR.
Trang PDF đã có text sẽ không bị OCR, nên PDF thường vẫn xử lý nhanh như trước.

### Cài đặt hệ thống

Ngoài `pip install -r requirements.txt`, cần cài thêm hai công cụ bên ngoài Python:

- **Tesseract OCR** kèm gói ngôn ngữ tiếng Việt (`vie`)
- **Poppler** (để chuyển trang PDF thành ảnh)

**Windows**
1. Cài Tesseract từ bản dựng UB Mannheim, chọn thêm *Vietnamese* ở bước chọn ngôn ngữ.
2. Tải Poppler cho Windows, giải nén rồi thêm thư mục `bin` vào `PATH`.
3. Nếu `tesseract` chưa nhận được, thêm thư mục cài đặt Tesseract vào `PATH`.

**macOS**
```bash
brew install tesseract tesseract-lang poppler
```

**Ubuntu / Debian**
```bash
sudo apt install tesseract-ocr tesseract-ocr-vie poppler-utils
```

Kiểm tra: `tesseract --list-langs` phải có `vie`.

### Cấu hình (tùy chọn)

| Biến môi trường | Mặc định  | Ý nghĩa                                         |
|-----------------|-----------|-------------------------------------------------|
| `OCR_LANGS`     | `vie+eng` | Ngôn ngữ OCR, nối bằng dấu `+`                  |
| `OCR_DPI`       | `300`     | Độ phân giải khi chuyển trang PDF thành ảnh     |

Nếu chưa cài gói `vie`, hệ thống tự dùng `eng` và ghi cảnh báo vào log.
Nếu chưa cài Tesseract, PDF có text và DOCX vẫn hoạt động bình thường;
chỉ bản scan và file ảnh bị báo lỗi kèm hướng dẫn.

### Metadata

Mỗi chunk có thêm `ocr` (`True` nếu nội dung của trang đến từ OCR) và `ocr_lang`.
File ảnh được coi là tài liệu một trang, nên trích dẫn hiển thị "Trang 1".

### Kiểm thử

```bash
pip install pytest
python -m pytest tests/test_ocr.py
```
