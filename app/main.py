from __future__ import annotations
import json
import shutil
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from .config import settings
from .llm.mlx_gemma import MLXGemma
from .memory import ConversationMemory, Message
from .rag.ingest import ingest_file
from .rag.retriever import Retriever
from .rag.store import ChunkMeta, FaissStore
from fastapi.responses import HTMLResponse
from typing import Iterator

app = FastAPI(title="MLX RAG server", version="1.0.0")

# Init dirs
Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
Path(settings.index_dir).mkdir(parents=True, exist_ok=True)
uploads_dir = Path(settings.data_dir) / "uploads"
uploads_dir.mkdir(parents=True, exist_ok=True)

# Init LLM (MLX + Gemma)
llm = MLXGemma(settings.mlx_model_dir)

# Init embeddings and store
embedder = Retriever(settings.embed_model, store=None)
store = FaissStore(settings.index_dir, embed_dim=embedder.dim)
retriever = Retriever(settings.embed_model, store=store)

# Memory
memory = ConversationMemory(max_messages=settings.max_history_messages)


# ==============================================================================
# Models
# ==============================================================================
class UploadResponse(BaseModel):
    doc_id: str
    filename: str

class ChatRequest(BaseModel):
    user_id: str = Field(..., description="User/session identifier for conversation memory")
    message: str
    rag: bool = True
    top_k: int | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    context_size: int | None = None

class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: int
    source_name: str
    text: str

class ChatResponse(BaseModel):
    answer: str
    retrieved: list[RetrievedChunk] = []


# ==============================================================================
# APIs
# ==============================================================================

# API - Health
@app.get("/")
def health() -> dict[str, str | bool]:
    return {"status": "ok"}


# API - Upload document
@app.post("/upload", response_model=UploadResponse)
def upload(file: UploadFile = File(...)) -> UploadResponse:
    try:
        filename = file.filename or "upload.bin"
        dest = uploads_dir / filename
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        doc_id = ingest_file(
            file_path=str(dest),
            original_name=filename,
            retriever=retriever,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )

        return UploadResponse(doc_id=doc_id, filename=filename)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Chat (sync) API
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        top_k = req.top_k or settings.top_k
        temperature = req.temperature if req.temperature is not None else settings.temperature
        max_tokens = req.max_tokens if req.max_tokens is not None else settings.max_tokens
        context_size = req.context_size if req.context_size is not None else settings.context_size
        retrieved: list[ChunkMeta] = []
        if req.rag:
            retrieved = retriever.retrieve(req.message, top_k=top_k)

        rag_block = _build_rag_block(retrieved)
        system_prompt = _build_system_prompt(rag_block)
        history: list[Message] = memory.get(req.user_id)
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for m in history:
            messages.append({"role": m.role, "content": m.content})
        
        messages.append({"role": "user", "content": req.message})
        answer = llm.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            context_size=context_size,
        )
        memory.append(req.user_id, "user", req.message)
        memory.append(req.user_id, "assistant", answer)

        return ChatResponse(
            answer=answer,
            retrieved=[RetrievedChunk(**r.__dict__) for r in retrieved],
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Chat (stream) API
@app.post("/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    top_k, temperature, max_tokens, context_size = _resolve_chat_params(req)
    retrieved: list[ChunkMeta] = retriever.retrieve(req.message, top_k=top_k) if req.rag else []
    rag_block = _build_rag_block(retrieved)
    system_prompt = _build_system_prompt(rag_block)
    history: list[Message] = memory.get(req.user_id)
    messages = _build_chat_messages(system_prompt, history, req.message)

    def event_stream():
        yield _sse("meta", _meta_payload(retrieved))
        try:
            stream = llm.stream_chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                context_size=context_size,
            )
            parts: list[str] = []
            for delta in _iter_deltas(stream):
                parts.append(delta)
                yield _sse("token", {"delta": delta})

            final_answer = "".join(parts)
            memory.append(req.user_id, "user", req.message)
            memory.append(req.user_id, "assistant", final_answer)
            yield _sse("done", {"ok": True})

        except Exception as e:
            yield _sse("error", {"detail": str(e)})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Documents list API
@app.get("/rag/docs")
def list_rag_docs():
    return {"documents": list(store.list_docs().values())}


# Delete document API
@app.delete("/rag/docs/{doc_id}")
def delete_rag_doc(doc_id: str) -> dict[str, object]:
    try:
        doc_map = store.list_docs()
        source_name = None
        if doc_id in doc_map:
            source_name = doc_map[doc_id].get("source_name")

        deleted = store.delete_doc(doc_id, embed_fn=retriever.embed)
        if not deleted:
            return {"ok": False, "deleted": False, "reason": "doc_id not found"}

        if source_name:
            p = uploads_dir / source_name
            if p.exists() and p.is_file():
                p.unlink(missing_ok=True)

        return {"ok": True, "deleted": True, "doc_id": doc_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Reset user memory API
@app.post("/memory/{user_id}/reset")
def reset_memory(user_id: str) -> dict[str, bool]:
    memory.reset(user_id)
    return {"ok": True}


# Web UI to test model
@app.get("/ui", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    ui_path = Path(__file__).parent / "ui" / "index.html"
    return HTMLResponse(ui_path.read_text(encoding="utf-8"))


# ==============================================================================
# Internals
# ==============================================================================

# System prompt
def _build_system_prompt(rag_block: str) -> str:
    system_prompt = (
        "You are a helpful assistant running locally.\n"
        "If provided with CONTEXT, use it as the primary source.\n"
        "If the answer is not in CONTEXT, say so and then answer from general knowledge.\n"
        "When referencing CONTEXT, be explicit about which source you used.\n"
    )
    if rag_block:
        system_prompt += "\n\nCONTEXT:\n" + rag_block

    return system_prompt


# Parameters builder
def _resolve_chat_params(req: ChatRequest) -> tuple[int, float, int, int]:
    top_k = req.top_k or settings.top_k
    temperature = req.temperature if req.temperature is not None else settings.temperature
    max_tokens = req.max_tokens if req.max_tokens is not None else settings.max_tokens
    context_size = req.context_size if req.context_size is not None else settings.context_size
    return top_k, temperature, max_tokens, context_size


# Chat messages builder
def _build_chat_messages(system_prompt: str, history: list[Message], user_text: str) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend({"role": m.role, "content": m.content} for m in history)
    messages.append({"role": "user", "content": user_text})
    return messages


# Format SSE payload
def _sse(event: str, data_obj: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data_obj, ensure_ascii=False)}\n\n"


# Convert an mlx stream (cumulative or delta) into yields deltas
def _iter_deltas(stream: Iterator[str]) -> Iterator[str]:
    last_full = ""
    for chunk in stream:
        if chunk.startswith(last_full):
            delta = chunk[len(last_full) :]
            last_full = chunk
        else:
            delta = chunk
            last_full += chunk
        if delta:
            yield delta


# Format full retrieved chunk text in meta
def _meta_payload(retrieved: list[ChunkMeta]) -> dict[str, list[dict[str, object]]]:
    return { "retrieved": [RetrievedChunk(**r.__dict__).model_dump() for r in retrieved] }


# RAG block builder
def _build_rag_block(retrieved: list[ChunkMeta]) -> str:
    if not retrieved:
        return ""
    snippets: list[str] = []
    for r in retrieved:
        txt = r.text
        if len(txt) > 2500:
            txt = txt[:2500] + "…"
        snippets.append(f"[{r.source_name} | doc={r.doc_id} | chunk={r.chunk_id}]\n{txt}")

    return "\n\n".join(snippets)
