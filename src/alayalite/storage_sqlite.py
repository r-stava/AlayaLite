import sqlite3
import numpy as np
import os
from typing import List, Tuple


class KVStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self._init_db()

    def _init_db(self):
        cur = self.conn.cursor()

        cur.execute("""
        CREATE TABLE IF NOT EXISTS kv_store (
            token_id INTEGER,
            layer INTEGER,
            position INTEGER,
            key BLOB,
            value BLOB,
            PRIMARY KEY (token_id, layer)
        )
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS meta (
            token_id INTEGER PRIMARY KEY,
            doc_id TEXT,
            session_id TEXT,
            text_span TEXT
        )
        """)

        self.conn.commit()

    @staticmethod
    def _to_blob(arr: np.ndarray) -> bytes:
        return arr.astype(np.float32).tobytes()

    @staticmethod
    def _from_blob(blob: bytes, dim: int) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32).reshape(dim)

    def put_kv(
        self,
        token_id: int,
        layer: int,
        position: int,
        key: np.ndarray,
        value: np.ndarray,
        doc_id: str = None,
        session_id: str = None,
        text_span: str = None
    ):
        cur = self.conn.cursor()

        cur.execute("""
        INSERT OR REPLACE INTO kv_store
        (token_id, layer, position, key, value)
        VALUES (?, ?, ?, ?, ?)
        """, (
            token_id,
            layer,
            position,
            self._to_blob(key),
            self._to_blob(value)
        ))

        if doc_id is not None:
            cur.execute("""
            INSERT OR REPLACE INTO meta
            (token_id, doc_id, session_id, text_span)
            VALUES (?, ?, ?, ?)
            """, (
                token_id,
                doc_id,
                session_id,
                text_span
            ))

        self.conn.commit()

    def get_kv_exact(
        self,
        token_ids: List[int],
        layer: int,
        dim: int
    ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        cur = self.conn.cursor()
        results = []

        for tid in token_ids:
            cur.execute("""
            SELECT token_id, key, value
            FROM kv_store
            WHERE token_id = ? AND layer = ?
            """, (tid, layer))

            row = cur.fetchone()
            if row:
                k = self._from_blob(row[1], dim)
                v = self._from_blob(row[2], dim)
                results.append((row[0], k, v))

        return results

    def scan_by_position(
        self,
        layer: int,
        pos_lo: int,
        pos_hi: int,
        dim: int
    ) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        cur = self.conn.cursor()
        cur.execute("""
        SELECT token_id, key, value
        FROM kv_store
        WHERE layer = ?
          AND position BETWEEN ? AND ?
        ORDER BY position
        """, (layer, pos_lo, pos_hi))

        rows = cur.fetchall()
        output = []

        for tid, k_blob, v_blob in rows:
            k = self._from_blob(k_blob, dim)
            v = self._from_blob(v_blob, dim)
            output.append((tid, k, v))

        return output
