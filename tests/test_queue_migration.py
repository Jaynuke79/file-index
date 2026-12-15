"""The two backoff columns are added to queue tables created by older versions
without rewriting any row, and a lost race between two processes is harmless."""

import sqlite3
import time

import pytest

from file_index import index as index_mod
from file_index.index import PENDING_DEEP, Index
from file_index.web import Store


def _seed(index, root, n=2):
    for i in range(n):
        fid = index.upsert_file(
            str(root / f"f{i}.jpg"), f"h{i}", 1, 100.0 + i, "image/jpeg", "image"
        )
        index.enqueue(fid, 2, PENDING_DEEP, "image", 100.0 + i)
    index.commit()


def _columns(db):
    return {r["name"]: r for r in db.execute("PRAGMA table_info(queue)")}


@pytest.fixture
def old_db(tmp_env):
    cfg, index, root = tmp_env
    _seed(index, root)
    index.db.execute("UPDATE queue SET retries=2, error='old failure' WHERE id=1")
    index.commit()
    index.db.execute("ALTER TABLE queue DROP COLUMN not_before")
    index.db.execute("ALTER TABLE queue DROP COLUMN outage_count")
    index.commit()
    assert "not_before" not in _columns(index.db)
    return cfg


def test_old_database_gains_both_columns_and_keeps_its_rows(old_db):
    index = Index(old_db.db_path)
    cols = _columns(index.db)
    assert {"not_before", "outage_count"} <= cols.keys()
    rows = index.db.execute("SELECT * FROM queue ORDER BY id").fetchall()
    assert len(rows) == 2
    assert [r["outage_count"] for r in rows] == [0, 0]
    assert [r["not_before"] for r in rows] == [None, None]
    assert (rows[0]["retries"], rows[0]["error"]) == (2, "old failure")
    index.close()


def test_opening_twice_changes_nothing(old_db):
    Index(old_db.db_path).close()
    index = Index(old_db.db_path)
    assert len(index.db.execute("SELECT 1 FROM queue").fetchall()) == 2
    index.close()


def test_only_the_missing_column_is_added(tmp_env):
    cfg, index, root = tmp_env
    _seed(index, root)
    index.db.execute("ALTER TABLE queue DROP COLUMN outage_count")
    index.commit()
    reopened = Index(cfg.db_path)
    assert {"not_before", "outage_count"} <= _columns(reopened.db).keys()
    reopened.close()


def test_a_lost_migration_race_is_tolerated(old_db, monkeypatch):
    real = Index._queue_has_column
    seen = set()

    def stale_first_look(self, name):
        if name not in seen:
            seen.add(name)
            self.db.execute(f"ALTER TABLE queue ADD COLUMN {name} INTEGER")
            return False
        return real(self, name)

    monkeypatch.setattr(Index, "_queue_has_column", stale_first_look)
    index = Index(old_db.db_path)
    assert {"not_before", "outage_count"} <= _columns(index.db).keys()
    index.close()


def test_any_other_migration_error_propagates(old_db, monkeypatch):
    monkeypatch.setattr(Index, "_queue_has_column", lambda self, name: False)
    index = Index.__new__(Index)
    index.db = sqlite3.connect(str(old_db.db_path))
    index.db.row_factory = sqlite3.Row
    index.db.execute("ALTER TABLE queue ADD COLUMN not_before REAL")
    with pytest.raises(sqlite3.OperationalError):
        index._migrate()


def test_read_only_store_reads_a_pre_change_file(old_db):
    store = Store(old_db.db_path)
    status = store.status()
    assert status["queue"]["tier2"] == {"pending_deep": 2}


def test_enqueue_conflict_clears_backoff(tmp_env):
    _cfg, index, root = tmp_env
    _seed(index, root, 1)
    qid = index.db.execute("SELECT id, file_id FROM queue").fetchone()
    index.defer(qid["id"], "transient: down", 600, PENDING_DEEP)
    index.enqueue(qid["file_id"], 2, PENDING_DEEP, "image", 100.0)
    row = index.db.execute("SELECT not_before, outage_count FROM queue").fetchone()
    assert (row["not_before"], row["outage_count"]) == (None, 0)


def test_completed_stages_clear_backoff(tmp_env):
    _cfg, index, root = tmp_env
    _seed(index, root, 2)
    first, second = (r["id"] for r in index.db.execute("SELECT id FROM queue ORDER BY id"))
    for qid in (first, second):
        index.defer(qid, "transient: down", 600, PENDING_DEEP)
    index.mark_done(first)
    index.set_queue_status(second, "pending_summary")
    rows = index.db.execute("SELECT not_before, outage_count FROM queue").fetchall()
    assert [(r["not_before"], r["outage_count"]) for r in rows] == [(None, 0), (None, 0)]


def test_defer_leaves_retries_alone(tmp_env):
    _cfg, index, root = tmp_env
    _seed(index, root, 1)
    qid = index.db.execute("SELECT id FROM queue").fetchone()["id"]
    index.defer(qid, "transient: down", 600, PENDING_DEEP)
    index.defer(qid, "transient: down", 600, PENDING_DEEP)
    row = index.db.execute("SELECT retries, outage_count, status FROM queue").fetchone()
    assert (row["retries"], row["outage_count"], row["status"]) == (0, 2, PENDING_DEEP)


def test_queue_stats_counts_waiting_and_keeps_existing_keys(tmp_env):
    _cfg, index, root = tmp_env
    _seed(index, root, 3)
    ids = [r["id"] for r in index.db.execute("SELECT id FROM queue ORDER BY id")]
    index.defer(ids[0], "transient: down", 600, PENDING_DEEP)
    index.db.execute("UPDATE queue SET not_before=? WHERE id=?", (time.time() - 5, ids[1]))
    stats = index.queue_stats()
    assert stats["tier2"] == {"pending_deep": 3}
    assert stats["tier1"] == {}
    assert stats["waiting"] == 1
    assert stats["next_retry_at"] > time.time()


def test_peek_pending_skips_items_until_not_before(tmp_env):
    _cfg, index, root = tmp_env
    _seed(index, root, 1)
    qid = index.db.execute("SELECT id FROM queue").fetchone()["id"]
    index.defer(qid, "transient: down", 600, PENDING_DEEP)
    assert index.peek_pending(tier=2) == []
    index.db.execute("UPDATE queue SET not_before=? WHERE id=?", (time.time() - 1, qid))
    assert [r["id"] for r in index.peek_pending(tier=2)] == [qid]


def test_schema_declares_the_columns_for_fresh_databases():
    assert "not_before REAL" in index_mod.SCHEMA
    assert "outage_count INTEGER NOT NULL DEFAULT 0" in index_mod.SCHEMA


def test_new_queue_columns_carry_no_restating_comments():
    block = index_mod.SCHEMA.split("CREATE TABLE IF NOT EXISTS queue")[1].split(");")[0]
    for line in block.splitlines():
        if "not_before" in line or "outage_count" in line:
            assert "--" not in line
