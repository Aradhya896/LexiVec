import json
import os
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
import mysql.connector
from mysql.connector import pooling

load_dotenv()

_pool = pooling.MySQLConnectionPool(
    pool_name="hybrid_rag_pool",
    pool_size=5,
    pool_reset_session=True,
    host=os.getenv("MYSQL_HOST", "localhost"),
    port=int(os.getenv("MYSQL_PORT", "3306")),
    user=os.getenv("MYSQL_USER", "root"),
    password=os.getenv("MYSQL_PASSWORD", ""),
    database=os.getenv("MYSQL_DATABASE", "hybrid_rag_db"),
)


@contextmanager
def get_db_connection():
    conn = _pool.get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_document(
    filename: str,
    file_type: str,
    file_size_bytes: int,
    chunk_count: int = 0,
    status: str = "indexed",
) -> int:
    query = """
        INSERT INTO documents (filename, file_type, file_size_bytes, chunk_count, status)
        VALUES (%s, %s, %s, %s, %s)
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, (filename, file_type, file_size_bytes, chunk_count, status))
        doc_id = cursor.lastrowid
        cursor.close()
        return doc_id


def insert_chunks(document_id: int, chunks: List[Dict[str, Any]]) -> None:
    query = """
        INSERT INTO document_chunks (document_id, chunk_index, faiss_id, content)
        VALUES (%s, %s, %s, %s)
    """
    rows = [
        (document_id, c["chunk_index"], c["faiss_id"], c["content"])
        for c in chunks
    ]
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.executemany(query, rows)
        cursor.close()


def get_all_documents() -> List[Dict[str, Any]]:
    query = """
        SELECT id, filename, file_type, file_size_bytes, chunk_count, status, uploaded_at
        FROM documents
        ORDER BY uploaded_at DESC
    """
    with get_db_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(query)
        rows = cursor.fetchall()
        cursor.close()
        return rows


def get_all_chunks_ordered() -> List[Dict[str, Any]]:
    query = """
        SELECT dc.id, dc.document_id, dc.chunk_index, dc.faiss_id, dc.content, d.filename
        FROM document_chunks dc
        JOIN documents d ON dc.document_id = d.id
        ORDER BY dc.faiss_id ASC
    """
    with get_db_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(query)
        rows = cursor.fetchall()
        cursor.close()
        return rows


def upsert_session(session_id: str, title: Optional[str] = None) -> None:
    query = """
        INSERT INTO chat_sessions (id, title)
        VALUES (%s, %s)
        ON DUPLICATE KEY UPDATE updated_at = CURRENT_TIMESTAMP
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(query, (session_id, title or "New Chat"))
        cursor.close()


def insert_chat_message(
    session_id: str,
    query_text: str,
    answer_text: str,
    alpha_weight: float,
    retrieved_sources: List[Dict[str, Any]],
) -> int:
    upsert_session(session_id, title=query_text[:80])
    query = """
        INSERT INTO chat_messages
            (session_id, query_text, answer_text, alpha_weight, retrieved_sources)
        VALUES (%s, %s, %s, %s, %s)
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            query,
            (
                session_id,
                query_text,
                answer_text,
                alpha_weight,
                json.dumps(retrieved_sources),
            ),
        )
        msg_id = cursor.lastrowid
        cursor.close()
        return msg_id


def get_session_history(session_id: str) -> List[Dict[str, Any]]:
    query = """
        SELECT id, session_id, query_text, answer_text, alpha_weight, retrieved_sources, created_at
        FROM chat_messages
        WHERE session_id = %s
        ORDER BY created_at ASC
    """
    with get_db_connection() as conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(query, (session_id,))
        rows = cursor.fetchall()
        cursor.close()
        for row in rows:
            if isinstance(row.get("retrieved_sources"), str):
                row["retrieved_sources"] = json.loads(row["retrieved_sources"])
        return rows


if __name__ == "__main__":
    with get_db_connection() as conn:
        cur = conn.cursor()
        cur.execute("SHOW TABLES;")
        tables = [row[0] for row in cur.fetchall()]
        cur.close()
        print("Connected to MySQL. Tables found:", tables)