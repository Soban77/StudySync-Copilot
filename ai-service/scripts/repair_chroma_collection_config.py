"""Safely repair empty Chroma 0.5 collection config metadata (dry-run by default).

Only a collection whose config is exactly `{}` is eligible. Vectors and chunk
metadata are left untouched. The persist directory is backed up before apply.
"""

import argparse
import json
import shutil
import sqlite3
import tempfile
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag import CHROMA_DIRECTORY, _collection_name

CHROMA_0523_DEFAULT_CONFIG = {
    "hnsw_configuration": {
        "space": "l2", "ef_construction": 100, "ef_search": 10,
        "num_threads": 8, "M": 16, "resize_factor": 1.2,
        "batch_size": 100, "sync_threshold": 1000,
        "_type": "HNSWConfigurationInternal",
    },
    "_type": "CollectionConfigurationInternal",
}


def repair(room_id: str, *, apply: bool, backup_root: Path | None = None) -> dict:
    collection_name = _collection_name(room_id)
    db_path = CHROMA_DIRECTORY / "chroma.sqlite3"
    connection = sqlite3.connect(db_path, timeout=15)
    try:
        row = connection.execute(
            "SELECT id, config_json_str FROM collections WHERE name = ?",
            (collection_name,),
        ).fetchone()
        if row is None:
            return {"status": "collection_not_found", "collection": collection_name}
        collection_id, config_str = row
        chunk_count = connection.execute(
            "SELECT COUNT(*) FROM embeddings e JOIN segments s ON s.id=e.segment_id WHERE s.collection=?",
            (collection_id,),
        ).fetchone()[0]
        if config_str != "{}":
            return {"status": "not_empty_config", "collection": collection_name, "config": config_str, "chunk_count": chunk_count}
        if chunk_count < 1:
            return {"status": "empty_collection", "collection": collection_name, "chunk_count": 0}
        report = {
            "status": "dry_run" if not apply else "backed_up_and_repaired",
            "collection": collection_name,
            "chunk_count": chunk_count,
            "previous_config": config_str,
            "replacement_config": CHROMA_0523_DEFAULT_CONFIG,
        }
        if not apply:
            return report
        target_root = backup_root or Path(tempfile.gettempdir()) / (
            "studyspace_chroma_compat_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        shutil.copytree(CHROMA_DIRECTORY, target_root)
        source_files = [(p.relative_to(CHROMA_DIRECTORY), p.stat().st_size) for p in CHROMA_DIRECTORY.rglob("*") if p.is_file()]
        backup_files = [(p.relative_to(target_root), p.stat().st_size) for p in target_root.rglob("*") if p.is_file()]
        if sorted(source_files) != sorted(backup_files):
            shutil.rmtree(target_root)
            raise RuntimeError("Persist-directory backup verification failed; collection was not changed")
        report["backup_path"] = str(target_root)
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE collections SET config_json_str = ? WHERE id = ? AND config_json_str = '{}'",
                (json.dumps(CHROMA_0523_DEFAULT_CONFIG, separators=(",", ":")), collection_id),
            )
            connection.commit()
            if connection.execute(
                "SELECT COUNT(*) FROM embeddings e JOIN segments s ON s.id=e.segment_id WHERE s.collection=?",
                (collection_id,),
            ).fetchone()[0] != chunk_count:
                raise RuntimeError("Chunk count changed during config repair")
        except Exception:
            connection.rollback()
            shutil.copy2(target_root / "chroma.sqlite3", db_path)
            raise
        return report
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-id", required=True)
    parser.add_argument("--apply", action="store_true", help="Back up and repair; default is dry-run")
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()
    result = repair(args.room_id, apply=args.apply, backup_root=args.backup_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in {"dry_run", "backed_up_and_repaired"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
