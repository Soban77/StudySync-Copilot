"""Safely backfill document_id metadata for uniquely mapped legacy Chroma chunks.

Dry-run is the default. Pass --apply to update Chroma metadata.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.postgres import connect_postgres
from app.rag import CHROMA_DIRECTORY, _collection_name, backfill_legacy_document_ids
from dotenv import dotenv_values


class SQLiteChromaMetadataStore:
    """Narrow SQLite adapter for metadata-only repair on legacy Chroma schemas."""

    def __init__(self, room_id: str):
        self.collection_name = _collection_name(room_id)
        self.connection = sqlite3.connect(CHROMA_DIRECTORY / "chroma.sqlite3", timeout=15)
        self._collection = self

    def get(self, *, where: dict[str, str], include: list[str]) -> dict[str, list]:
        del include
        rows = self.connection.execute(
            """
            SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value
            FROM embeddings e
            JOIN segments s ON s.id = e.segment_id
            JOIN collections c ON c.id = s.collection
            JOIN embedding_metadata filename_meta ON filename_meta.id = e.id
                AND filename_meta.key = 'filename'
                AND filename_meta.string_value = ?
            JOIN embedding_metadata m ON m.id = e.id
            WHERE c.name = ?
            ORDER BY e.id, m.key
            """,
            (where["filename"], self.collection_name),
        ).fetchall()
        metadata_by_id: dict[str, dict] = {}
        for vector_id, key, string_value, int_value, float_value, bool_value in rows:
            value = (
                bool(bool_value) if bool_value is not None
                else int_value if int_value is not None
                else float_value if float_value is not None
                else string_value
            )
            metadata_by_id.setdefault(vector_id, {})[key] = value
        return {"ids": list(metadata_by_id), "metadatas": list(metadata_by_id.values())}

    def update(self, *, ids: list[str], metadatas: list[dict]) -> None:
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            for vector_id, metadata in zip(ids, metadatas):
                rows = self.connection.execute(
                    """
                    SELECT e.id FROM embeddings e
                    JOIN segments s ON s.id = e.segment_id
                    JOIN collections c ON c.id = s.collection
                    WHERE c.name = ? AND e.embedding_id = ?
                    """,
                    (self.collection_name, vector_id),
                ).fetchall()
                if len(rows) != 1:
                    raise RuntimeError(f"Expected one Chroma vector row for {vector_id}, found {len(rows)}")
                self.connection.execute(
                    "INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, 'document_id', ?)",
                    (rows[0][0], metadata["document_id"]),
                )
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise

    def close(self) -> None:
        self.connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-id", required=True)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--document-id", required=True)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply metadata updates; without this flag the script only reports a dry run.",
    )
    args = parser.parse_args()

    server_env = Path(__file__).resolve().parents[2] / "server" / ".env"
    server_database_url = dotenv_values(server_env).get("DATABASE_URL")
    connection = connect_postgres(server_database_url)
    try:
        rows = connection.execute(
            'SELECT "id", "filename" FROM "Document" WHERE "roomId" = %s AND "filename" = %s',
            (args.room_id, args.filename),
        ).fetchall()
    finally:
        connection.close()

    room_documents = [
        {"document_id": str(document_id), "filename": filename}
        for document_id, filename in rows
    ]
    vector_store = SQLiteChromaMetadataStore(args.room_id)
    try:
        report = backfill_legacy_document_ids(
            args.room_id,
            args.filename,
            args.document_id,
            room_documents=room_documents,
            dry_run=not args.apply,
            store=vector_store,
        )
    finally:
        vector_store.close()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] in {"dry_run", "backfilled", "already_backfilled"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
