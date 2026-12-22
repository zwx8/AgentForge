"""Local, single-process build checkpoints. Never execute saved source."""

import json
import logging
import os
import re
import tempfile
import time
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

MAX_CHECKPOINT_BYTES = 40 * 1024 * 1024
_REPLACE_ATTEMPTS = 10
logger = logging.getLogger(__name__)


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def fingerprint(value):
    return sha256(canonical(value)).hexdigest()


def _is_transient_replace_error(exc: BaseException) -> bool:
    """Windows often locks the destination while status polls / AV scan the file."""
    if isinstance(exc, PermissionError):
        return True
    if not isinstance(exc, OSError):
        return False
    winerror = getattr(exc, "winerror", None)
    if winerror in {5, 32}:  # access denied / sharing violation
        return True
    return exc.errno in {11, 13, 16}  # EAGAIN / EACCES / EBUSY


def _atomic_replace(src: str, dest: Path) -> None:
    last_error: BaseException | None = None
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dest)
            return
        except OSError as exc:
            if not _is_transient_replace_error(exc):
                raise
            last_error = exc
            time.sleep(0.05 * (2 ** min(attempt, 4)))
    # Last resort on Windows: non-atomic overwrite so a live build does not die
    # solely because Explorer/AV/status polling held the previous file open.
    logger.warning(
        "Atomic checkpoint replace failed after retries (%s); falling back to direct write for %s",
        type(last_error).__name__ if last_error else "unknown",
        dest.name,
    )
    dest.write_bytes(Path(src).read_bytes())


class CheckpointStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key):
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key):
            raise KeyError(key)
        return self.root / (key + ".json")

    def save(self, key, payload):
        path = self.path(key)
        raw = canonical({"version": 1, "payload": payload, "digest": fingerprint(payload)})
        if len(raw) > MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint too large.")
        fd, name = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            _atomic_replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)

    def load(self, key):
        path = self.path(key)
        if not path.is_file():
            raise KeyError(key)
        with path.open("rb") as stream:
            raw = stream.read(MAX_CHECKPOINT_BYTES + 1)
        if len(raw) > MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint too large.")
        envelope = json.loads(raw)
        payload = envelope["payload"]
        if envelope["version"] != 1 or fingerprint(payload) != envelope["digest"]:
            raise ValueError("Invalid checkpoint integrity.")
        return payload

    def list_keys(self) -> list[str]:
        """Return persisted build ids under this store root."""
        keys: list[str] = []
        for path in self.root.glob("*.json"):
            if path.is_file() and re.fullmatch(r"[0-9a-f]{32}", path.stem):
                keys.append(path.stem)
        return keys


class BuildCheckpoint:
    def __init__(self, store, key, payload):
        self.store = store
        self.key = key
        self.payload = payload

    def save(self):
        self.store.save(self.key, self.payload)

    def begin(self, request, development_plan, agent_spec, project_plan):
        identity = fingerprint(
            [request, development_plan, agent_spec, project_plan.model_dump(mode="json")]
        )
        if self.payload.get("identity") != identity:
            self.payload.update(identity=identity, files={})
            self.payload.pop("runtime_test_report", None)
            self.payload.pop("runtime_repair_history", None)
            self.save()
        return dict(self.payload.get("files", {}))

    def accept(self, files):
        files = dict(files)
        if files != self.payload.get("files"):
            self.payload.pop("runtime_test_report", None)
            self.payload.pop("runtime_repair_history", None)
        self.payload["files"] = files
        self.save()

    def accept_runtime(self, files, test_report, history):
        self.payload.update(
            files=dict(files),
            runtime_test_report=test_report,
            runtime_repair_history=list(history),
        )
        self.save()


current_checkpoint = ContextVar("current_checkpoint", default=None)
