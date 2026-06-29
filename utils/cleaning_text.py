import re


def clean_text(text: str) -> str:
    """
    Minimal cleaning for RAG pipeline testing.
    Keeps meaning intact while fixing formatting issues.
    """

    # ✅ Remove line breaks
    text = text.replace("\n", " ")

    # ✅ Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)

    # ✅ Strip leading/trailing spaces
    return text.strip()