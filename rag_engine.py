import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import database

load_dotenv()

INDEX_DIR = Path("indexes")
INDEX_DIR.mkdir(exist_ok=True)
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    if len(scores) == 0:
        return scores
    min_val = float(np.min(scores))
    max_val = float(np.max(scores))
    if max_val - min_val < 1e-9:
        return np.ones_like(scores, dtype=np.float32) if max_val > 0 else np.zeros_like(scores, dtype=np.float32)
    return ((scores - min_val) / (max_val - min_val)).astype(np.float32)


class HybridRAGEngine:
    def __init__(self) -> None:
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.faiss_index: faiss.IndexFlatIP = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Okapi] = None

        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip() or None
        self.llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
        self.llm_client = (
            OpenAI(api_key=api_key, base_url=base_url)
            if api_key and api_key != "your_api_key_here"
            else None
        )

        self._load_or_rebuild_indexes()

    def _load_or_rebuild_indexes(self) -> None:
        self.chunks = database.get_all_chunks_ordered()
        if not self.chunks:
            self.faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
            self.bm25 = None
            return

        tokenized_corpus = [_tokenize(c["content"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        if FAISS_INDEX_PATH.exists():
            loaded_index = faiss.read_index(str(FAISS_INDEX_PATH))
            if loaded_index.ntotal == len(self.chunks):
                self.faiss_index = loaded_index
                return

        # Rebuild FAISS index from MySQL chunks if missing or out of sync
        texts = [c["content"] for c in self.chunks]
        embeddings = self.embedder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        self.faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.faiss_index.add(embeddings)
        faiss.write_index(self.faiss_index, str(FAISS_INDEX_PATH))

    @staticmethod
    def extract_text(file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(str(file_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages).strip()
        if ext == ".txt":
            return file_path.read_text(encoding="utf-8", errors="ignore").strip()
        raise ValueError(f"Unsupported file type: {ext}. Only .pdf and .txt are supported.")

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []

        chunks: List[str] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                last_space = cleaned.rfind(" ", start, end)
                if last_space > start + chunk_size // 2:
                    end = last_space
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= text_len:
                break
            start = max(end - overlap, start + 1)

        return chunks

    def ingest_file(self, file_path: Path, filename: str) -> Dict[str, Any]:
        text = self.extract_text(file_path)
        text_chunks = self.chunk_text(text)
        if not text_chunks:
            raise ValueError("No readable text could be extracted from the file.")

        file_size = file_path.stat().st_size
        file_type = file_path.suffix.lower().lstrip(".")

        embeddings = self.embedder.encode(
            text_chunks, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

        start_faiss_id = self.faiss_index.ntotal
        self.faiss_index.add(embeddings)
        faiss.write_index(self.faiss_index, str(FAISS_INDEX_PATH))

        doc_id = database.insert_document(
            filename=filename,
            file_type=file_type,
            file_size_bytes=file_size,
            chunk_count=len(text_chunks),
            status="indexed",
        )

        chunk_records = [
            {
                "chunk_index": idx,
                "faiss_id": start_faiss_id + idx,
                "content": content,
            }
            for idx, content in enumerate(text_chunks)
        ]
        database.insert_chunks(doc_id, chunk_records)

        # Refresh in-memory corpus & BM25 index
        self.chunks = database.get_all_chunks_ordered()
        self.bm25 = BM25Okapi([_tokenize(c["content"]) for c in self.chunks])

        return {
            "document_id": doc_id,
            "filename": filename,
            "file_type": file_type,
            "file_size_bytes": file_size,
            "chunk_count": len(text_chunks),
            "status": "indexed",
        }

    def retrieve(self, query: str, alpha: float = 0.5, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.chunks or self.bm25 is None or self.faiss_index.ntotal == 0:
            return []

        alpha = max(0.0, min(1.0, float(alpha)))
        n_chunks = len(self.chunks)
        top_k = min(top_k, n_chunks)

        # 1. BM25 sparse scores across all chunks
        query_tokens = _tokenize(query)
        raw_bm25 = np.array(self.bm25.get_scores(query_tokens), dtype=np.float32)
        norm_bm25 = _min_max_normalize(raw_bm25)

        # 2. FAISS dense cosine similarity scores across all chunks
        query_vec = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        similarities, indices = self.faiss_index.search(query_vec, n_chunks)

        raw_dense = np.zeros(n_chunks, dtype=np.float32)
        for sim, idx in zip(similarities[0], indices[0]):
            if 0 <= idx < n_chunks:
                raw_dense[idx] = float(sim)
        norm_dense = _min_max_normalize(raw_dense)

        # 3. Weighted hybrid fusion: alpha=0 -> BM25 only, alpha=1 -> FAISS only
        hybrid_scores = alpha * norm_dense + (1.0 - alpha) * norm_bm25
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "bm25_score": round(float(norm_bm25[idx]), 4),
                    "vector_score": round(float(norm_dense[idx]), 4),
                    "hybrid_score": round(float(hybrid_scores[idx]), 4),
                }
            )
        return results

    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        if not retrieved_chunks:
            return "No indexed documents were found. Please upload a PDF or TXT file first."

        context_blocks = [
            f"[Source {i + 1}: {c['filename']} (Chunk {c['chunk_index']}, Hybrid Score: {c['hybrid_score']})]\n{c['content']}"
            for i, c in enumerate(retrieved_chunks)
        ]
        context_text = "\n\n---\n\n".join(context_blocks)

        if self.llm_client is None:
            return (
                "LLM_API_KEY is not configured in .env yet, so I couldn't generate an LLM answer. "
                "Here is the top retrieved chunk:\n\n"
                f"{retrieved_chunks[0]['content']}"
            )

        system_prompt = (
            "You are a precise technical assistant. Answer the user's question using ONLY the provided "
            "source chunks. Cite sources inline as [Source 1], [Source 2], etc. If the context does not "
            "contain the answer, state that clearly."
        )
        user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    def ask(
        self, query: str, session_id: str, alpha: float = 0.5, top_k: int = 5
    ) -> Dict[str, Any]:
        retrieved = self.retrieve(query=query, alpha=alpha, top_k=top_k)
        answer = self.generate_answer(query=query, retrieved_chunks=retrieved)
        database.insert_chat_message(
            session_id=session_id,
            query_text=query,
            answer_text=answer,
            alpha_weight=alpha,
            retrieved_sources=retrieved,
        )
        return {
            "session_id": session_id,
            "query": query,
            "alpha": alpha,
            "answer": answer,
            "sources": retrieved,
        }


if __name__ == "__main__":
    engine = HybridRAGEngine()
    print(f"HybridRAGEngine ready. Indexed chunks: {len(engine.chunks)}")