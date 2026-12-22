import json
from threading import Barrier, Lock

import pytest

from backend.app.agents.generator.project_code_generator import (
    ProjectCodeGenerator,
    ProjectGenerationError,
)
from backend.app.llm.telemetry import BuildMetrics, current_metrics
from backend.tests.test_project_code_generator import (
    SOURCES,
)
from backend.tests.test_project_code_generator import (
    generation_kwargs as generation_kwargs,
)
from backend.tests.test_project_code_generator import (
    project_plan as project_plan,
)
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)


@pytest.mark.parametrize("fail", [False, True])
def test_parallel_batches_and_metrics(generation_kwargs, fail):
    barrier = Barrier(2, timeout=5)
    lock = Lock()
    calls = []
    metrics = BuildMetrics()

    class Client:
        def chat_json(self, messages, **kwargs):
            data = json.loads(messages[-1]["content"])
            path = data["target_file"]["path"]
            assert current_metrics.get() is metrics
            with lock:
                calls.append(path)
            metrics.begin_call(False)
            try:
                barrier.wait()
                if fail and path == "custom_logic.py":
                    raise RuntimeError("mock failure")
                if path in ("main.py", "tests/test_custom_logic.py"):
                    assert data["dependency_files"] == {
                        "custom_logic.py": SOURCES["custom_logic.py"]
                    }
                return {"path": path, "content": SOURCES[path]}
            finally:
                metrics.end_call(None, not (fail and path == "custom_logic.py"), 0.01)

    token = current_metrics.set(metrics)
    try:
        generator = ProjectCodeGenerator(Client(), max_parallel_files=2)
        if fail:
            with pytest.raises(ProjectGenerationError) as exc:
                generator.generate(**generation_kwargs)
            assert exc.value.failed_path == "custom_logic.py"
            assert set(calls) == {"custom_logic.py", "README.md"}
            # Independent siblings keep their result when a peer fails.
            assert metrics.snapshot()["files"]["README.md"]["status"] == "completed"
        else:
            result = generator.generate(**generation_kwargs)
            assert result.is_complete
            assert result.files == SOURCES
            assert set(calls[:2]) == {"custom_logic.py", "README.md"}
            assert metrics.snapshot()["completed_files"] == 4
        assert metrics.snapshot()["model"]["calls"] == len(calls)
        assert metrics.snapshot()["model"]["in_flight"] == 0
    finally:
        current_metrics.reset(token)


@pytest.mark.parametrize("value", [0, 9, True, 1.5])
def test_invalid_parallel_limit(value):
    with pytest.raises(ValueError):
        ProjectCodeGenerator(object(), max_parallel_files=value)
