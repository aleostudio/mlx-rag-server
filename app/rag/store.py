from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from collections import defaultdict
import faiss
import json
import numpy as np

@dataclass
class ChunkMeta:
    doc_id: str
    chunk_id: int
    source_name: str
    text: str

class DocSummary(TypedDict):
    doc_id: str
    source_name: str
    chunks: int

class FaissStore:

    # Initialize or load a FAISS index with persistent metadata
    def __init__(self, index_dir: str, embed_dim: int):    
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "vectors.faiss"
        self.meta_path = self.index_dir / "meta.jsonl"
        self.embed_dim = embed_dim
        self.index: faiss.Index = faiss.IndexFlatIP(embed_dim)
        self._meta: list[ChunkMeta] = []
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self._meta = self._load_meta()


    def _load_meta(self) -> list[ChunkMeta]:
        out: list[ChunkMeta] = []
        with self.meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                obj: dict[str, object] = json.loads(line)
                out.append(ChunkMeta(**obj))

        return out


    def _append_meta(self, items: list[ChunkMeta]) -> None:
        with self.meta_path.open("a", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it.__dict__, ensure_ascii=False) + "\n")


    def add(self, embeddings: np.ndarray, metas: list[ChunkMeta]) -> None:
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
        vecs = embeddings / norms
        self.index.add(vecs.astype(np.float32))
        self._append_meta(metas)
        self._meta.extend(metas)

        faiss.write_index(self.index, str(self.index_path))

    def search(self, query_emb: np.ndarray, top_k: int) -> list[ChunkMeta]:
        if self.index.ntotal == 0:
            return []
        q = query_emb.astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-12)
        _, I = self.index.search(q.reshape(1, -1), top_k)
        results: list[ChunkMeta] = []
        for idx in I[0]:
            if idx < 0 or idx >= len(self._meta):
                continue
            results.append(self._meta[idx])

        return results


    def list_docs(self) -> dict[str, DocSummary]:
        docs: dict[str, DocSummary] = {}
        for m in self._meta:
            d = docs.setdefault(
                m.doc_id,
                {"doc_id": m.doc_id, "source_name": m.source_name, "chunks": 0},
            )
            d["chunks"] += 1

        return docs


    def delete_doc(self, doc_id: str, embed_fn) -> bool:
        if not self._meta:
            return False
        remaining: list[ChunkMeta] = [m for m in self._meta if m.doc_id != doc_id]
        if len(remaining) == len(self._meta):
            return False
        self._rebuild(remaining, embed_fn)

        return True


    def _rebuild(self, metas: list[ChunkMeta], embed_fn) -> None:
        self.index = faiss.IndexFlatIP(self.embed_dim)
        self._meta = []
        if self.meta_path.exists():
            self.meta_path.unlink(missing_ok=True)

        if not metas:
            if self.index_path.exists():
                self.index_path.unlink(missing_ok=True)
            return

        by_doc: dict[str, list[ChunkMeta]] = defaultdict(list)
        for m in metas:
            by_doc[m.doc_id].append(m)

        rebuilt: list[ChunkMeta] = []
        texts: list[str] = []

        for d, items in by_doc.items():
            items_sorted = sorted(items, key=lambda x: x.chunk_id)
            for new_i, it in enumerate(items_sorted):
                rebuilt_meta = ChunkMeta(
                    doc_id=it.doc_id,
                    chunk_id=new_i,
                    source_name=it.source_name,
                    text=it.text,
                )
                rebuilt.append(rebuilt_meta)
                texts.append(it.text)

        embs = embed_fn(texts)

        self.add(embs, rebuilt)
