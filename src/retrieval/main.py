"""
Lab 4 FastAPI API.

@author: Sebastian Silva & Aarti Dashore
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid=190380
@version: 2.0.0+w26
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, StreamingResponse
from starlette.staticfiles import StaticFiles

from retrieval.config import DEFAULT_CONTEXT_DOCS, DEFAULT_TEMPERATURE, LLM_BASE_URL, LLM_MODEL
from retrieval.llm import LLMClient
from retrieval.rag import RAGSystem
from retrieval.retriever import DocumentRetriever

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global instances
retriever = None
rag_system = None

# In-memory session store: { session_id: [{"role": ..., "content": ...}, ...] }
conversation_sessions: dict[str, list] = {}

# Ownership store: { filename: session_id } — pre-loaded files have no entry.
document_owners: dict[str, str] = {}

# Documents directory
DOCS_DIR = Path("documents")

# Max file size: 20MB
MAX_FILE_SIZE = 20 * 1024 * 1024

# Token budget for conversation history (rough char-based estimate: ~4 chars per token)
# Reserve 2048 tokens for context docs + system prompt + new answer headroom.
# Remaining budget: (4096 - 2048) * 4 chars = ~8192 chars of history.
MAX_HISTORY_CHARS = 8_192

# Memory / meta-question keywords — these questions are about the conversation
# itself, so we skip RAG retrieval and let the LLM answer from history alone.
_MEMORY_TRIGGERS = (
    "what did i",
    "what did you",
    "what did we",
    "do you remember",
    "earlier you said",
    "you mentioned",
    "last question",
    "previous question",
    "my last",
    "remind me",
    "what was",
    "recap",
    "summarize our",
    "summarize this conversation",
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _is_memory_query(question: str) -> bool:
    """Return True if the question is about the conversation history itself.

    When True, RAG retrieval is skipped so the LLM can answer directly from
    the injected conversation_history without polluting the context with
    unrelated document chunks.

    Args:
        question: The user's question string.

    Returns:
        True if the question appears to be a meta/memory query.
    """
    lower = question.lower().strip()
    return any(lower.startswith(trigger) or trigger in lower for trigger in _MEMORY_TRIGGERS)


def _trim_history(history: list[dict], max_chars: int = MAX_HISTORY_CHARS) -> list[dict]:
    """Trim conversation history to stay within the character budget.

    Removes the *oldest* user/assistant pairs first (pair-wise deletion) so
    the most recent context is always preserved.  A single message is never
    split; if one message alone exceeds the budget it is kept as-is so the
    LLM always receives at least the most recent turn.

    Args:
        history: List of {"role": ..., "content": ...} dicts (mutated in-place
                 copy — the original list is not modified).
        max_chars: Maximum total character budget across all messages.

    Returns:
        A new list that fits within *max_chars*.
    """
    # Work on a shallow copy so we never mutate the session list here
    trimmed = list(history)

    def _total_chars(msgs: list[dict]) -> int:
        return sum(len(m.get("content", "")) for m in msgs)

    # Drop oldest pairs (user + assistant) until we fit in the budget.
    while _total_chars(trimmed) > max_chars and len(trimmed) >= 2:
        # Find the first user message and its following assistant reply
        if trimmed[0]["role"] == "user" and len(trimmed) > 1 and trimmed[1]["role"] == "assistant":
            trimmed = trimmed[2:]  # drop the oldest pair
        else:
            # Malformed history (e.g. consecutive user turns) — just drop one
            trimmed = trimmed[1:]

    return trimmed


def build_full_prompt(system_prompt: str, question: str, sources: list[dict]) -> str:
    """
    Build the exact prompt string the backend intends to send to the LLM.
    This keeps prompt-preview formatting consistent with server behavior.
    """
    context_blocks = []
    for i, src in enumerate(sources, start=1):
        meta = src.get("metadata") or {}
        source_name = meta.get("source") or src.get("id") or f"Doc {i}"
        text = src.get("text") or ""
        context_blocks.append(f"--- [{i}] {source_name} ---\n{text}")

    context_str = "\n\n".join(context_blocks) if context_blocks else "(no context retrieved)"

    return (
        "SYSTEM:\n"
        f"{system_prompt}\n\n"
        "CONTEXT DOCUMENTS:\n"
        f"{context_str}\n\n"
        "USER QUESTION:\n"
        f"{question}"
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    documents_indexed: int
    message: str
    rag_available: bool


class SearchRequest(BaseModel):
    """Request model for search."""

    query: str
    n_results: int = 5
    use_hybrid: bool = True
    use_reranking: bool = True


class SearchResponse(BaseModel):
    """Response model for search."""

    query: str
    results: list[dict]
    count: int


class RAGRequest(BaseModel):
    """Request model for RAG query."""

    question: str
    n_context_docs: int = DEFAULT_CONTEXT_DOCS
    temperature: float = DEFAULT_TEMPERATURE
    system_prompt: Optional[str] = None
    session_id: Optional[str] = None  # Client passes this to maintain conversation memory


class RAGResponse(BaseModel):
    """Response model for RAG query."""

    question: str
    answer: str
    context: list[dict]
    context_count: int
    full_prompt: str
    session_id: str  # Always returned so client can pass it on the next turn


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        logger.info("Loading models...")

        global retriever, rag_system
        retriever = DocumentRetriever()
        docs_dir = "tests/data" if "PYTEST_CURRENT_TEST" in os.environ else "documents"
        num_docs = retriever.index_documents(docs_dir)
        logger.info(f"Indexed {num_docs} chunks successfully!")

        llm_client = LLMClient(base_url=LLM_BASE_URL, model=LLM_MODEL, timeout=120.0)
        rag_system = RAGSystem(retriever=retriever, llm_client=llm_client)
        logger.info("RAG system initialized.")

    except Exception as e:
        logger.error(f"Failed to initialize on startup: {str(e)}")

    yield

    logger.info("Application shutting down (lifespan)...")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Lab 5 Document Retrieval API",
    description="Semantic + Hybrid Search with optional reranking; RAG endpoint with system prompt support.",
    version="2.0.0+w26",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Search for documents relevant to the query."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if request.n_results < 1 or request.n_results > 20:
        raise HTTPException(status_code=400, detail="n_results must be between 1 and 20")

    try:
        results = retriever.search(
            request.query,
            request.n_results,
            use_hybrid=request.use_hybrid,
            use_reranking=request.use_reranking,
        )
        return SearchResponse(query=request.query, results=results, count=len(results))
    except Exception as e:
        logger.error("Search error: %s", e)
        raise HTTPException(status_code=500, detail="Search failed")


@app.post("/rag", response_model=RAGResponse)
async def rag_query(request: RAGRequest):
    """Answer a question using Retrieval-Augmented Generation with short-term memory."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if request.n_context_docs < 1 or request.n_context_docs > 10:
        raise HTTPException(status_code=400, detail="n_context_docs must be between 1 and 10")

    if not (0.0 <= request.temperature <= 1.0):
        raise HTTPException(status_code=400, detail="temperature must be between 0.0 and 1.0")

    # Resolve or create session
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = []
    history = conversation_sessions[session_id]

    logger.info(
        "Session: %s | incoming: %s | history: %d msgs",
        session_id,
        request.session_id,
        len(history),
    )

    try:
        # Append the user turn before querying so memory queries can see it
        history.append({"role": "user", "content": request.question})

        # Trim history to stay within token budget (pair-wise oldest-first deletion)
        trimmed_history = _trim_history(history)

        # Skip RAG retrieval for meta/memory questions — let the LLM answer
        # purely from conversation history to avoid irrelevant document noise.
        skip_retrieval = _is_memory_query(request.question)
        if skip_retrieval:
            logger.info("Memory query detected — skipping RAG retrieval for: %r", request.question)

        result = rag_system.query(
            question=request.question,
            n_results=0 if skip_retrieval else request.n_context_docs,
            temperature=request.temperature,
            system_prompt=request.system_prompt,
            conversation_history=trimmed_history,
        )

        sources = result.get("sources", [])
        system_prompt_used = request.system_prompt or ""
        full_prompt = build_full_prompt(system_prompt_used, request.question, sources)

        # Surface retrieval/LLM errors as 502 so clients can distinguish them
        if "error" in result:
            error_key = result["error"]
            status = 504 if error_key == "timeout" else 502
            raise HTTPException(status_code=status, detail=result["answer"])

        # Append assistant reply and persist trimmed history back to session
        history.append({"role": "assistant", "content": result["answer"]})
        # Re-trim after appending the new assistant turn
        conversation_sessions[session_id] = _trim_history(history)

        return RAGResponse(
            question=result["question"],
            answer=result["answer"],
            context=sources,
            context_count=result["n_docs_retrieved"],
            full_prompt=full_prompt,
            session_id=session_id,
        )

    except HTTPException:
        raise
    except RuntimeError as e:
        logger.error("LLM error during RAG query: %s", e)
        raise HTTPException(status_code=502, detail="LLM error: request failed")
    except Exception as e:
        logger.error("RAG query error: %s", e)
        raise HTTPException(status_code=500, detail="RAG query failed")


@app.post("/rag/stream")
async def rag_stream(request: RAGRequest):
    """Stream a RAG answer token by token — first token arrives immediately."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if request.n_context_docs < 1 or request.n_context_docs > 10:
        raise HTTPException(status_code=400, detail="n_context_docs must be between 1 and 10")

    if not (0.0 <= request.temperature <= 1.0):
        raise HTTPException(status_code=400, detail="temperature must be between 0.0 and 1.0")

    # Resolve or create session
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = []
    history = conversation_sessions[session_id]

    # Skip retrieval for memory/meta questions
    skip_retrieval = _is_memory_query(request.question)
    if skip_retrieval:
        logger.info("Memory query detected (stream) — skipping retrieval for: %r", request.question)

    # Retrieve docs and build prompt (skipped for memory queries)
    n_results = 0 if skip_retrieval else request.n_context_docs
    retrieved = (
        rag_system.retriever.search(request.question, n_results=n_results)
        if not skip_retrieval
        else []
    )
    context = rag_system._build_context(retrieved)
    prompt = rag_system._create_prompt(request.question, context)
    system_prompt = rag_system._get_system_prompt(request.system_prompt)

    # Append user message and trim before sending
    history.append({"role": "user", "content": request.question})
    trimmed_history = _trim_history(history)

    async def token_generator():
        full_answer = []
        try:
            # Use the fully-async httpx client so every token is flushed
            # to the browser immediately without blocking the event loop.
            async for token in rag_system.llm_client.generate_stream_async(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=request.temperature,
                conversation_history=trimmed_history[:-1],
            ):
                full_answer.append(token)
                yield token
        except RuntimeError as e:
            logger.error("Stream error: %s", e)
            yield "\n[Error: stream interrupted]"
        finally:
            answer = "".join(full_answer)
            if answer:
                history.append({"role": "assistant", "content": answer})
                conversation_sessions[session_id] = _trim_history(history)

    headers = {
        "X-Accel-Buffering": "no",  # disable nginx/proxy buffering
        "Cache-Control": "no-cache",
    }
    return StreamingResponse(token_generator(), media_type="text/plain", headers=headers)


@app.post("/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    session_id: Optional[str] = None,
) -> dict[str, object]:
    """Upload one or more PDF or TXT files to index into the vector store."""
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized")

    allowed = {".pdf", ".txt"}
    DOCS_DIR.mkdir(exist_ok=True)

    # Track ownership — use provided session_id or mint a new one
    owner = session_id or str(uuid.uuid4())

    results: list[dict[str, object]] = []

    for file in files:
        filename = file.filename
        if not filename:
            results.append({"filename": None, "status": "rejected", "reason": "Missing filename"})
            continue

        suffix = Path(filename).suffix.lower()

        if suffix not in allowed:
            results.append(
                {
                    "filename": filename,
                    "status": "rejected",
                    "reason": f"unsupported file type '{suffix}' — only .pdf and .txt allowed",
                }
            )
            continue

        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE:
            results.append(
                {
                    "filename": filename,
                    "status": "rejected",
                    "reason": f"file too large — max size is {MAX_FILE_SIZE // (1024 * 1024)}MB",
                }
            )
            continue

        dest = DOCS_DIR / filename

        if dest.exists():
            results.append(
                {"filename": filename, "status": "skipped", "reason": "file already exists"}
            )
            continue

        try:
            dest.write_bytes(contents)
            chunks = retriever.index_file(str(dest))
            logger.info("Uploaded and indexed '%s' - %d chunks", filename, chunks)
            document_owners[filename] = owner
            results.append({"filename": filename, "status": "indexed", "chunks": chunks})
        except Exception as e:
            logger.error("Upload failed for '%s': %s", filename, e)
            if dest.exists():
                dest.unlink()
            results.append({"filename": filename, "status": "failed", "reason": str(e)})

    uploaded_count = sum(1 for result in results if result.get("status") == "indexed")
    return {"uploaded": uploaded_count, "results": results, "session_id": owner}


@app.get("/documents")
async def list_documents(session_id: Optional[str] = None):
    """List all documents, flagging which ones the caller owns."""
    DOCS_DIR.mkdir(exist_ok=True)
    files = []
    for f in sorted(DOCS_DIR.iterdir()):
        if f.suffix.lower() in {".pdf", ".txt"} and f.is_file():
            owner = document_owners.get(f.name)
            files.append(
                {
                    "filename": f.name,
                    "size_kb": round(f.stat().st_size / 1024, 1),
                    "type": f.suffix.lower().lstrip("."),
                    "owned": owner is not None and owner == session_id,
                }
            )
    return {"documents": files, "count": len(files)}


@app.delete("/documents/{filename}")
async def delete_document(filename: str, session_id: Optional[str] = None):
    """Delete a document — only the uploading session may delete it."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    dest = DOCS_DIR / filename
    if not dest.exists():
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")

    owner = document_owners.get(filename)
    if owner is None:
        raise HTTPException(
            status_code=403, detail="This file is pre-loaded and cannot be deleted."
        )
    if owner != session_id:
        raise HTTPException(status_code=403, detail="You can only delete files you uploaded.")

    try:
        dest.unlink()
        document_owners.pop(filename, None)
        logger.info("Deleted document '%s'", filename)
        return {"filename": filename, "deleted": True}
    except Exception as e:
        logger.error("Failed to delete '%s': %s", filename, e)
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {e}")


@app.delete("/rag/session/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation history for a given session."""
    conversation_sessions.pop(session_id, None)
    return {"session_id": session_id, "cleared": True}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the API is running."""
    if retriever is None:
        return HealthResponse(
            status="unhealthy",
            message="Retriever not initialized",
            documents_indexed=0,
            rag_available=False,
        )

    return HealthResponse(
        status="healthy",
        message="API is running and ready",
        documents_indexed=retriever.document_count,
        rag_available=(rag_system is not None and retriever.document_count > 0),
    )


@app.exception_handler(Exception)
async def general_exception_handler(_request, exc):
    """Handle unexpected exceptions."""
    logger.error("Unexpected error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/test/error")
async def test_error():
    raise RuntimeError("Something went wrong")


app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    print("To run this application:")
    print("uv run uvicorn src.retrieval.main:app --reload")
    print("\nThen open: http://localhost:8000")
# syntax check
