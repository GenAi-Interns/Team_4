import re

PAGE_LABEL_RE = re.compile(
    r"^(?:[\w&.,()/'-]+\s+){0,10}page\s+\d+\s*(?:of|/)\s*\d+\s*$",
    re.IGNORECASE,
)

MIN_TEXT_LENGTH = 40
MIN_WORD_COUNT = 6


def chunk_quality_rejection_reason(text: str) -> str:
    normalized_text = " ".join(str(text or "").split()).strip()
    if not normalized_text:
        return "empty_text"
    if PAGE_LABEL_RE.match(normalized_text):
        return "page_header_footer"
    word_count = len(re.findall(r"\b[a-zA-Z0-9]+\b", normalized_text))
    if len(normalized_text) < MIN_TEXT_LENGTH and word_count < MIN_WORD_COUNT:
        return "low_information_short_text"
    return ""
