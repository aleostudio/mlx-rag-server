from __future__ import annotations
import numpy as np
from sentence_transformers import SentenceTransformer
from .store import ChunkMeta, FaissStore

class Retriever:

    # Initialize embedding model and optionally attach a vector store
    def __init__(self, embed_model_name: str, store: FaissStore | None = None):
        self.embedder = SentenceTransformer(embed_model_name)
        self.store = store


    @property
    def dim(self) -> int:
        return self.embedder.get_sentence_embedding_dimension()


    # Embed a list of texts into vectors
    def embed(self, texts: list[str]) -> np.ndarray:    
        vectors = self.embedder.encode(texts, normalize_embeddings=False)
        return np.asarray(vectors, dtype=np.float32)


    # Retrieve top-k chunks for a query
    def retrieve(self, query: str, top_k: int) -> list[ChunkMeta]:
        if self.store is None:
            return []
        q_emb = self.embed([query])[0]
        return self.store.search(q_emb, top_k=top_k)
