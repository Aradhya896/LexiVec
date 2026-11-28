import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import database
from rag_engine import HybridRAGEngine

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
STATIC_DIR = Path("static")
STATIC_DIR.mkdir(exist_ok=True)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question")
    session_id: Optional[str] = Field(default=None, description="Chat session ID")
    alpha: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="0.0 = pure BM25 keyword, 1.0 = pure FAISS semantic",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_engine = HybridRAGEngine()
    yield


app = FastAPI(
    title="Hybrid RAG API",
    description="BM25 Sparse + FAISS Dense Hybrid RAG with MySQL Persistence",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "Hybrid RAG API is running. Visit /docs for Swagger UI."})


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Only .pdf and .txt files are allowed.",
        )

    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename).name}"
    dest_path = UPLOAD_DIR / safe_name

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = app.state.rag_engine.ingest_file(dest_path, Path(file.filename).name)
        return {"message": "Document indexed successfully.", "document": result}
    except ValueError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}")


@app.post("/api/ask")
async def ask_question(payload: AskRequest):
    session_id = payload.session_id or f"session-{uuid.uuid4().hex[:8]}"
    try:
        result = app.state.rag_engine.ask(
            query=payload.query.strip(),
            session_id=session_id,
            alpha=payload.alpha,
            top_k=payload.top_k,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}")


@app.get("/api/documents")
async def list_documents():
    docs = database.get_all_documents()
    return {"documents": docs}


@app.get("/api/sessions")
async def list_sessions():
    with database.get_db_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT id, title, created_at, updated_at FROM chat_sessions ORDER BY updated_at DESC"
        )
        sessions = cursor.fetchall()
        cursor.close()
    return {"sessions": sessions}


@app.get("/api/history/{session_id}")
async def get_history(session_id: str):
    messages = database.get_session_history(session_id)
    return {"session_id": session_id, "messages": messages}