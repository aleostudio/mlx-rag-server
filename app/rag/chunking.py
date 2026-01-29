from __future__ import annotations

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    clean_text = (text or "").strip()
    if not clean_text:
        return []

    chunks: list[str] = []
    n: int = len(clean_text)
    step: int = max(1, chunk_size - overlap)
    i: int = 0

    while i < n:
        chunk = clean_text[i : i + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        i += step

    return chunks
