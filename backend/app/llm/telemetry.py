"""Build-local, thread-safe telemetry; no prompt or response storage."""

from contextvars import ContextVar
from threading import Lock
from time import perf_counter

current_metrics = ContextVar("build_metrics", default=None)


class BuildMetrics:
    def __init__(self):
        self.lock = Lock()
        self.started = perf_counter()
        self.stage = "queued"
        self.stage_started = self.started
        self.stage_seconds = {}
        self.finished = False
        self.round = 0
        self.files = {}
        self.calls = 0
        self.successes = 0
        self.failures = 0
        self.retries = 0
        self.in_flight = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cached_tokens = 0
        self.unknown_usage = 0
        self.unknown_cache = 0
        self.request_seconds = 0.0
        self.by_model = {}
        self.context = dict(requests=0, optimized_requests=0, original_bytes=0, sent_bytes=0)

    def transition(self, stage, terminal=False):
        with self.lock:
            now = perf_counter()
            self.stage_seconds[self.stage] = (
                self.stage_seconds.get(self.stage, 0) + now - self.stage_started
            )
            self.stage = stage
            self.stage_started = now
            self.finished = terminal

    def begin_round(self, paths):
        with self.lock:
            self.round += 1
            self.files = {p: {"status": "pending"} for p in paths}

    def file(self, path, status, **details):
        with self.lock:
            self.files[path] = {"status": status, **details}

    def begin_call(self, retry, model=None):
        with self.lock:
            self.calls += 1
            self.in_flight += 1
            self.retries += int(retry)
            if model is not None:
                bucket = self._model_bucket(model)
                bucket["calls"] += 1
                bucket["in_flight"] += 1
                bucket["retries"] += int(retry)

    def _model_bucket(self, model):
        return self.by_model.setdefault(
            model,
            dict.fromkeys(
                (
                    "calls",
                    "successes",
                    "failures",
                    "retries",
                    "in_flight",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "cached_tokens",
                    "unknown_usage",
                    "unknown_cache",
                    "request_seconds",
                ),
                0,
            ),
        )

    def end_call(self, response, succeeded, elapsed, model=None):
        usage = getattr(response, "usage", None)
        values = [
            getattr(usage, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        ]
        known = all(type(v) is int and v >= 0 for v in values)
        cache = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
        with self.lock:
            if model is not None:
                bucket = self._model_bucket(model)
                bucket["in_flight"] -= 1
                bucket["successes"] += int(succeeded)
                bucket["failures"] += int(not succeeded)
                bucket["request_seconds"] += elapsed
                if known:
                    for key, value in zip(
                        ("prompt_tokens", "completion_tokens", "total_tokens"),
                        values,
                        strict=True,
                    ):
                        bucket[key] += value
                else:
                    bucket["unknown_usage"] += 1
                if type(cache) is int and cache >= 0:
                    bucket["cached_tokens"] += cache
                else:
                    bucket["unknown_cache"] += 1
            self.in_flight -= 1
            self.successes += int(succeeded)
            self.failures += int(not succeeded)
            self.request_seconds += elapsed
            if known:
                self.prompt_tokens += values[0]
                self.completion_tokens += values[1]
                self.total_tokens += values[2]
            else:
                self.unknown_usage += 1
            if type(cache) is int and cache >= 0:
                self.cached_tokens += cache
            else:
                self.unknown_cache += 1

    def record_context(self, before, after):
        with self.lock:
            self.context["requests"] += 1
            self.context["optimized_requests"] += int(after < before)
            self.context["original_bytes"] += before
            self.context["sent_bytes"] += after

    def snapshot(self):
        with self.lock:
            now = self.stage_started if self.finished else perf_counter()
            stages = dict(self.stage_seconds)
            if not self.finished:
                stages[self.stage] = stages.get(self.stage, 0) + now - self.stage_started
            return {
                "elapsed_seconds": round(now - self.started, 3),
                "stage_seconds": {k: round(v, 3) for k, v in stages.items()},
                "generation_round": self.round,
                "total_files": len(self.files),
                "completed_files": sum(f["status"] == "completed" for f in self.files.values()),
                "files": {k: dict(v) for k, v in self.files.items()},
                "context": dict(self.context),
                "models": {k: dict(v) for k, v in self.by_model.items()},
                "model": {
                    k: getattr(self, k)
                    for k in (
                        "calls",
                        "successes",
                        "failures",
                        "retries",
                        "in_flight",
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "cached_tokens",
                        "unknown_usage",
                        "unknown_cache",
                        "request_seconds",
                    )
                },
            }
