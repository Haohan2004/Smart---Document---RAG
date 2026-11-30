import re
from langchain_core.output_parsers import StrOutputParser
from src.prompt import CONDENSE_PROMPT

_FOLLOWUP_PATTERN = re.compile(
    r"\b("
    r"nó|chúng|họ|đó|này|kia|ấy|vậy|thế|"
    r"còn|thế còn|vậy thì|ngoài ra|"
    r"trên|vừa rồi|trước đó|phần đó|mục đó|ý đó|"
    r"chi tiết hơn|rõ hơn|cụ thể hơn|giải thích thêm|nói thêm|ví dụ|"
    r"it|its|they|them|this|that|these|those|above|previous|more|else"
    r")\b",
    re.IGNORECASE,
)


def _needs_rewrite(question: str) -> bool:
    """Chỉ viết lại khi câu hỏi có dấu hiệu tham chiếu ngữ cảnh trước đó."""
    stripped = question.strip()
    if not stripped:
        return False
    if len(stripped.split()) <= 2:
        return True
    return bool(_FOLLOWUP_PATTERN.search(stripped))


def build_history(messages, max_turns=4):
    history = []

    for m in messages[-max_turns * 2:]:
        role = "User" if m["role"] == "user" else "Assistant"
        history.append(f"{role}: {m['content']}")

    return "\n".join(history)

def rewrite_with_history(question, messages, llm):
    # Sao chép lịch sử để không thay đổi dữ liệu gốc
    messages = messages.copy()

    # Loại câu hỏi hiện tại nếu đã được thêm vào lịch sử
    if (
        messages
        and messages[-1]["role"] == "user"
        and messages[-1]["content"] == question
    ):
        messages.pop()

    history = build_history(messages)

    # Không có lịch sử hoặc câu hỏi đã độc lập thì giữ nguyên
    if not history or not _needs_rewrite(question):
        return question

    # Dùng LLM (temperature=0 nếu hỗ trợ) để viết lại câu hỏi
    rewrite_llm = llm.bind(temperature=0.0) if hasattr(llm, "bind") else llm
    chain = CONDENSE_PROMPT | rewrite_llm | StrOutputParser()

    rewritten_question = chain.invoke({
        "history": history,
        "question": question
    }).strip()

    print("Original:", question)
    print("Rewritten:", rewritten_question)
    return rewritten_question or question
