import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.repair_chroma_collection_config import repair


class ChromaCompatibilityRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "persist"
        self.root.mkdir()
        connection = sqlite3.connect(self.root / "chroma.sqlite3")
        connection.executescript(
            "CREATE TABLE collections(id TEXT, name TEXT, config_json_str TEXT);"
            "CREATE TABLE segments(id TEXT, collection TEXT);"
            "CREATE TABLE embeddings(id TEXT, segment_id TEXT);"
        )
        connection.execute("INSERT INTO collections VALUES ('c1','room_test','{}')")
        connection.execute("INSERT INTO segments VALUES ('s1','c1')")
        connection.executemany("INSERT INTO embeddings VALUES (?, 's1')", [("e1",), ("e2",)])
        connection.commit()
        connection.close()
        (self.root / "vectors.bin").write_bytes(b"existing-vector-data")

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, apply=False, backup=None):
        with patch("scripts.repair_chroma_collection_config.CHROMA_DIRECTORY", self.root), patch(
            "scripts.repair_chroma_collection_config._collection_name", return_value="room_test"
        ):
            return repair("room-id", apply=apply, backup_root=backup)

    def test_dry_run_never_changes_collection_configuration(self):
        result = self._run()
        self.assertEqual(result["status"], "dry_run")
        connection = sqlite3.connect(self.root / "chroma.sqlite3")
        self.assertEqual(connection.execute("SELECT config_json_str FROM collections").fetchone()[0], "{}")
        connection.close()

    def test_apply_backs_up_and_changes_only_config_without_losing_vectors(self):
        backup = Path(self.temp.name) / "backup"
        result = self._run(apply=True, backup=backup)
        self.assertEqual(result["status"], "backed_up_and_repaired")
        self.assertEqual((backup / "vectors.bin").read_bytes(), b"existing-vector-data")
        connection = sqlite3.connect(self.root / "chroma.sqlite3")
        config = json.loads(connection.execute("SELECT config_json_str FROM collections").fetchone()[0])
        self.assertEqual(config["_type"], "CollectionConfigurationInternal")
        self.assertEqual(connection.execute("SELECT count(*) FROM embeddings").fetchone()[0], 2)
        connection.close()

    def test_nonempty_or_empty_collection_configs_are_not_rewritten(self):
        connection = sqlite3.connect(self.root / "chroma.sqlite3")
        connection.execute("UPDATE collections SET config_json_str = ?", ('{"_type":"already-set"}',))
        connection.commit(); connection.close()
        self.assertEqual(self._run(apply=True)["status"], "not_empty_config")


if __name__ == "__main__":
    unittest.main()
