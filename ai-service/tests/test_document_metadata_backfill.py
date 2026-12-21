import sqlite3
from unittest.mock import Mock

from app import rag
from app.rag import backfill_legacy_document_ids


class FakeVectorStore:
    def __init__(self, metadatas):
        self.records = [
            {"id": f"chunk-{index}", "metadata": dict(metadata)}
            for index, metadata in enumerate(metadatas)
        ]
        self.get = Mock(side_effect=self._get)
        self._collection = Mock()
        self._collection.update.side_effect = self._update

    def _get(self, *, where, include):
        selected = [record for record in self.records if record["metadata"].get("filename") == where["filename"]]
        return {
            "ids": [record["id"] for record in selected],
            "metadatas": [dict(record["metadata"]) for record in selected],
        }

    def _update(self, *, ids, metadatas):
        by_id = dict(zip(ids, metadatas))
        for record in self.records:
            if record["id"] in by_id:
                record["metadata"] = dict(by_id[record["id"]])


def test_unique_legacy_filename_dry_run_reports_chunks_without_mutating():
    store = FakeVectorStore([{"filename": "OpenMP.pdf", "page": page} for page in range(1, 12)])
    report = backfill_legacy_document_ids(
        "room-a", "OpenMP.pdf", "doc-a",
        room_documents=[{"filename": "OpenMP.pdf", "document_id": "doc-a"}],
        dry_run=True,
        store=store,
    )
    assert report["status"] == "dry_run"
    assert report["matched_chunks"] == 11
    assert report["updated_chunks"] == 11
    store._collection.update.assert_not_called()
    assert all("document_id" not in record["metadata"] for record in store.records)


def test_unique_legacy_filename_apply_is_idempotent():
    store = FakeVectorStore([{"filename": "OpenMP.pdf", "page": page} for page in range(1, 12)])
    mapping = [{"filename": "OpenMP.pdf", "document_id": "doc-a"}]
    first = backfill_legacy_document_ids("room-a", "OpenMP.pdf", "doc-a", room_documents=mapping, dry_run=False, store=store)
    second = backfill_legacy_document_ids("room-a", "OpenMP.pdf", "doc-a", room_documents=mapping, dry_run=False, store=store)
    assert first["status"] == "backfilled" and first["updated_chunks"] == 11
    assert second["status"] == "already_backfilled" and second["updated_chunks"] == 0
    assert all(record["metadata"]["document_id"] == "doc-a" for record in store.records)


def test_duplicate_database_filename_is_skipped_without_touching_vectors():
    store = FakeVectorStore([{"filename": "OpenMP.pdf", "page": 1}])
    report = backfill_legacy_document_ids(
        "room-a", "OpenMP.pdf", "doc-a",
        room_documents=[
            {"filename": "OpenMP.pdf", "document_id": "doc-a"},
            {"filename": "OpenMP.pdf", "document_id": "doc-b"},
        ],
        dry_run=False,
        store=store,
    )
    assert report["status"] == "skipped_ambiguous_filename"
    assert report["matching_documents"] == 2
    store.get.assert_not_called()
    store._collection.update.assert_not_called()


def test_existing_conflicting_vector_document_id_is_skipped():
    store = FakeVectorStore([{"filename": "OpenMP.pdf", "document_id": "other-doc"}])
    report = backfill_legacy_document_ids(
        "room-a", "OpenMP.pdf", "doc-a",
        room_documents=[{"filename": "OpenMP.pdf", "document_id": "doc-a"}],
        dry_run=False,
        store=store,
    )
    assert report["status"] == "skipped_conflicting_vector_ids"
    store._collection.update.assert_not_called()


def test_document_status_counts_backfilled_ids_in_the_correct_room(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "CHROMA_DIRECTORY", tmp_path)
    connection = sqlite3.connect(tmp_path / "chroma.sqlite3")
    connection.executescript(
        """
        CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT);
        CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT);
        CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT);
        CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT);
        """
    )
    connection.execute("INSERT INTO collections VALUES ('collection-a', 'room_room-a')")
    connection.execute("INSERT INTO collections VALUES ('collection-b', 'room_room-b')")
    connection.execute("INSERT INTO segments VALUES ('segment-a', 'collection-a')")
    connection.execute("INSERT INTO segments VALUES ('segment-b', 'collection-b')")
    for index in range(11):
        connection.execute("INSERT INTO embeddings VALUES (?, 'segment-a', ?)", (index + 1, f"vec-a-{index}"))
        connection.execute("INSERT INTO embedding_metadata VALUES (?, 'document_id', 'doc-a')", (index + 1,))
    connection.execute("INSERT INTO embeddings VALUES (20, 'segment-b', 'vec-b')")
    connection.execute("INSERT INTO embedding_metadata VALUES (20, 'document_id', 'doc-a')")
    connection.commit()
    connection.close()

    status = rag.document_index_status("room-a", "doc-a")
    assert status == {"document_id": "doc-a", "status": "ready", "chunk_count": 11}
