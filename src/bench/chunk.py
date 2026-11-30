"""Фрагменти корпусу зі зсувами у вихідному тексті."""

CHUNK_SIZE = 1000
OVERLAP = 200


def chunk_document(
    doc_id: str, text: str, *, size: int = CHUNK_SIZE, overlap: int = OVERLAP,
) -> list[dict]:
    """Віддає перевагу межі абзацу, зберігаючи дослівні зрізи."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Потрібно 0 ≤ перекриття < розмір фрагмента")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind("\n\n", start + max(size // 2, overlap + 1), end)
            if boundary != -1:
                end = boundary + 2
        excerpt = text[start:end]
        if excerpt.strip():
            chunks.append({
                "chunk_id": f"{doc_id}:{start}",
                "doc_id": doc_id,
                "text": excerpt,
                "start": start,
                "end": end,
            })
        if end == len(text):
            break
        start = end - overlap
    return chunks
