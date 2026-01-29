from __future__ import annotations
import uuid
import numpy as np
from .chunking import chunk_text
from .loaders import load_text_from_file
from .retriever import Retriever
from .store import ChunkMeta

def ingest_file(file_path: str, original_name: str, retriever: Retriever, chunk_size: int, overlap: int) -> str:
    text, _ = load_text_from_file(file_path)
    doc_id = str(uuid.uuid4())
    chunks: list[str] = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("No text could be extracted from the uploaded document")

    embs: np.ndarray = retriever.embed(chunks)
    metas: list[ChunkMeta] = [
        ChunkMeta(doc_id=doc_id, chunk_id=i, source_name=original_name, text=c)
        for i, c in enumerate(chunks)
    ]

    if retriever.store is None:
        raise RuntimeError("Retriever store not initialized")

    retriever.store.add(embs, metas)

    return doc_id
