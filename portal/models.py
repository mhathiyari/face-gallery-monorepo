from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ClaimRecord:
    claim_id: int
    person_id: str
    name: str
    email: str
    status: str
    message: str | None
    share_url: str | None
    decision_note: str | None
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "created_at": self.created_at,
            "decision_note": self.decision_note,
            "email": self.email,
            "message": self.message,
            "name": self.name,
            "person_id": self.person_id,
            "share_url": self.share_url,
            "status": self.status,
            "updated_at": self.updated_at,
        }


class ClaimStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def submit_claim(
        self,
        *,
        person_id: str,
        name: str,
        email: str,
        message: str | None = None,
    ) -> ClaimRecord:
        now = _utc_now()
        with sqlite3.connect(self.db_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO claims (
                    person_id, name, email, status, message, share_url, decision_note, created_at, updated_at
                ) VALUES (?, ?, ?, 'pending', ?, NULL, NULL, ?, ?)
                """,
                (person_id, name, email, message, now, now),
            )
            claim_id = int(cursor.lastrowid)
            connection.commit()
        return self.get_claim(claim_id)

    def get_claim(self, claim_id: int) -> ClaimRecord:
        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute(
                """
                SELECT claim_id, person_id, name, email, status, message, share_url, decision_note, created_at, updated_at
                FROM claims
                WHERE claim_id = ?
                """,
                (claim_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Claim {claim_id} not found")
        return _row_to_claim(row)

    def list_claims(self, *, status: str | None = None) -> list[ClaimRecord]:
        query = """
            SELECT claim_id, person_id, name, email, status, message, share_url, decision_note, created_at, updated_at
            FROM claims
        """
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at DESC, claim_id DESC"
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(query, params).fetchall()
        return [_row_to_claim(row) for row in rows]

    def decide_claim(
        self,
        claim_id: int,
        *,
        status: str,
        share_url: str | None = None,
        decision_note: str | None = None,
    ) -> ClaimRecord:
        if status not in {"approved", "rejected"}:
            raise ValueError("status must be 'approved' or 'rejected'")

        now = _utc_now()
        with sqlite3.connect(self.db_path) as connection:
            cursor = connection.execute(
                """
                UPDATE claims
                SET status = ?, share_url = ?, decision_note = ?, updated_at = ?
                WHERE claim_id = ?
                """,
                (status, share_url, decision_note, now, claim_id),
            )
            connection.commit()
        if cursor.rowcount == 0:
            raise KeyError(f"Claim {claim_id} not found")
        return self.get_claim(claim_id)

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT,
                    share_url TEXT,
                    decision_note TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_claims_status_created ON claims(status, created_at DESC)"
            )
            connection.commit()


def _row_to_claim(row: tuple[Any, ...]) -> ClaimRecord:
    return ClaimRecord(
        claim_id=int(row[0]),
        person_id=str(row[1]),
        name=str(row[2]),
        email=str(row[3]),
        status=str(row[4]),
        message=str(row[5]) if row[5] is not None else None,
        share_url=str(row[6]) if row[6] is not None else None,
        decision_note=str(row[7]) if row[7] is not None else None,
        created_at=str(row[8]),
        updated_at=str(row[9]),
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
