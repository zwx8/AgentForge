import json

import pytest

from backend.app.agents.generator.checkpoint import BuildCheckpoint, CheckpointStore

KEY = "a" * 32


def test_round_trip(tmp_path):
    store = CheckpointStore(tmp_path)
    store.save(KEY, {"request": "test", "files": {"main.py": "print(1)"}})
    assert CheckpointStore(tmp_path).load(KEY)["files"] == {"main.py": "print(1)"}


def test_tamper(tmp_path):
    store = CheckpointStore(tmp_path)
    store.save(KEY, {"request": "test"})
    path = store.path(KEY)
    envelope = json.loads(path.read_bytes())
    envelope["payload"]["request"] = "changed"
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError):
        store.load(KEY)


def test_invalid_key(tmp_path):
    with pytest.raises(KeyError):
        CheckpointStore(tmp_path).load("../escape")


def test_accept(tmp_path):
    store = CheckpointStore(tmp_path)
    checkpoint = BuildCheckpoint(store, KEY, {"request": "test"})
    checkpoint.accept({"main.py": "print(1)"})
    assert store.load(KEY)["files"]["main.py"] == "print(1)"


def test_runtime_progress_persisted_and_invalidated_on_file_change(tmp_path):
    store = CheckpointStore(tmp_path)
    cp = BuildCheckpoint(store, KEY, {"request": "test"})
    files = {"main.py": "print(1)"}
    cp.accept_runtime(files, {"status": "failed"}, [{"attempt": 1}])
    saved = store.load(KEY)
    assert saved["files"] == files
    assert saved["runtime_test_report"] == {"status": "failed"}
    assert saved["runtime_repair_history"] == [{"attempt": 1}]
    cp.accept(files)
    assert store.load(KEY)["runtime_test_report"]["status"] == "failed"
    cp.accept({"main.py": "print(2)"})
    assert "runtime_test_report" not in store.load(KEY)
    assert "runtime_repair_history" not in store.load(KEY)
