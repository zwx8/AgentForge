import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from backend.app.sandbox.acceptance_executor import (
    DockerAcceptanceExecutor,
    build_acceptance_bootstrap_arg,
    managed_case_state,
    resolve_invocation,
    resolve_launch,
)
from backend.app.sandbox.executor import SandboxExecutionConfig, SandboxExecutionError
from backend.app.sandbox.workspace import SandboxWorkspaceManager

@pytest.mark.parametrize("path,source,requested,expected", [
    ("main.py", "print(1)", "script", "script"),
    ("src/example/cli.py", "from .core import run", "script", "module"),
    ("example/cli.py", "from ..core import run", "script", "module"),
    ("src/example/__main__.py", "from .cli import main", "module", "module"),
    ("example/cli.py", "import json", "module", "module"),
    ("main.py", "# from .core import run", "script", "script"),
])
def test_launch_contract(path, source, requested, expected):
    assert resolve_launch(requested, path, {path: source}) == expected

@pytest.mark.parametrize("path", ["main.py", "src/main.py", "src/bad-name/cli.py"])
def test_invalid_relative_entrypoint(path):
    with pytest.raises(ValueError):
        resolve_launch("script", path, {path: "from .core import run"})


def test_reject_host_path_as_case_state(tmp_path):
    with pytest.raises(SandboxExecutionError, match="state identity"):
        DockerAcceptanceExecutor(
            SandboxExecutionConfig(), wheelhouse=tmp_path,
            fixtures=tmp_path, case_state=str(tmp_path),
        )


@pytest.mark.parametrize(
    "launch,entrypoint,argv,expected",
    [
        ("module", "main.py", ["draft", "T001"], ["-m", "main", "draft", "T001"]),
        ("module", "main.py", ["main.py", "draft", "T001"], ["-m", "main", "draft", "T001"]),
        ("script", "main.py", ["main.py", "ingest", "a.json"], ["/workspace/main.py", "ingest", "a.json"]),
        (
            "module",
            "main.py",
            ["python", "-c", "print(open('README.md').read())"],
            ["-c", "print(open('README.md').read())"],
        ),
        ("module", "main.py", ["pytest", "tests/test_rules.py", "-v"], ["-m", "pytest", "tests/test_rules.py", "-v"]),
        ("module", "main.py", ["-m", "pytest", "tests"], ["-m", "pytest", "tests"]),
        # Empty argv launches entrypoint alone (no-subcommand proofs).
        ("module", "main.py", [], ["-m", "main"]),
        ("script", "main.py", [], ["/workspace/main.py"]),
    ],
)
def test_resolve_invocation_modes(launch, entrypoint, argv, expected):
    assert resolve_invocation(launch, entrypoint, argv) == expected


def test_acceptance_bootstrap_arg_injects_gateway_model():
    raw = build_acceptance_bootstrap_arg(
        ["requests"],
        ["main.py", "draft"],
        model_enabled=True,
        gateway_model="qwen3:4b-instruct",
    )
    payload = json.loads(raw)
    assert payload[0] == ["requests"]
    assert payload[1] == ["main.py", "draft"]
    assert payload[2] is True
    assert payload[3] == "qwen3:4b-instruct"
    assert payload[4] is False
    disabled = json.loads(
        build_acceptance_bootstrap_arg(
            [],
            ["--help"],
            model_enabled=False,
            gateway_model="qwen3:4b-instruct",
        )
    )
    assert disabled[2] is False
    assert disabled[3] == ""
    assert disabled[4] is False


def test_acceptance_bootstrap_arg_persist_scratch_flag():
    raw = build_acceptance_bootstrap_arg(
        [],
        ["/workspace/main.py", "load"],
        model_enabled=True,
        gateway_model="qwen3:4b-instruct",
        persist_scratch=True,
    )
    payload = json.loads(raw)
    assert payload[4] is True


@pytest.mark.skipif(
    os.environ.get("AGENTFORGE_RUN_DOCKER_TESTS") != "1",
    reason="Set AGENTFORGE_RUN_DOCKER_TESTS=1 for real Docker execution.",
)
def test_case_state_survives_steps_and_is_isolated_and_cleaned(tmp_path):
    manager = SandboxWorkspaceManager(tmp_path / "workspaces")
    source = '''import json, pathlib, sys
path = pathlib.Path(sys.argv[2])
if sys.argv[1] == 'write':
    path.write_text('remembered', encoding='utf-8')
print(json.dumps({'exists': path.exists(), 'value': path.read_text() if path.exists() else None}))
'''
    volumes = []
    with manager.managed({"main.py": source}) as workspace:
        def run(state, operation):
            executor = DockerAcceptanceExecutor(
                SandboxExecutionConfig(timeout_seconds=30),
                wheelhouse=tmp_path, fixtures=tmp_path, case_state=state,
            )
            result = executor.run_step(
                workspace, launch="script", entrypoint="main.py",
                step=SimpleNamespace(argv=(operation, "{scratch}/memory.json"), stdin=""),
                requirements=(),
            )
            assert result.exit_code == 0, result.stderr
            assert not result.timed_out
            return json.loads(result.stdout)

        with managed_case_state() as state:
            volumes.append(state)
            assert run(state, "write")["value"] == "remembered"
            assert run(state, "read")["value"] == "remembered"
        with pytest.raises(RuntimeError, match="deliberate"):
            with managed_case_state() as other:
                volumes.append(other)
                assert other != state
                assert run(other, "read") == {"exists": False, "value": None}
                raise RuntimeError("deliberate failure to exercise cleanup")
    for name in volumes:
        for resource in ("volume", "container"):
            result = subprocess.run(
                ["docker", resource, "inspect", name], capture_output=True,
                timeout=15, check=False,
            )
            assert result.returncode != 0, f"Leaked {resource}: {name}"
    assert manager.active_count == 0


@pytest.mark.skipif(
    os.environ.get("AGENTFORGE_RUN_DOCKER_TESTS") != "1",
    reason="Set AGENTFORGE_RUN_DOCKER_TESTS=1 for real Docker execution.",
)
def test_runner_executes_persistence_case(tmp_path):
    from contextlib import contextmanager
    from backend.app.agents.generator.checkpoint import fingerprint
    from backend.app.sandbox.acceptance_runner import AgentAcceptanceRunner
    from backend.app.schemas.acceptance_plan import AcceptanceCase

    source = '''import pathlib, sys
path = pathlib.Path(sys.argv[2])
if sys.argv[1] == 'write':
    path.write_text('saved', encoding='utf-8')
print(path.read_text() if path.exists() else 'empty')
'''
    files = {"main.py": source}
    request = "Persist local state across CLI invocations."
    snapshot = {"project_name": "state_agent", "entrypoint": "main.py"}
    project_plan = SimpleNamespace(
        **snapshot, acceptance_criteria=(request,),
        files=(SimpleNamespace(path="main.py"),), model_dump=lambda **kwargs: snapshot,
    )

    def case(case_id, kind, operations):
        return AcceptanceCase.model_validate_json(json.dumps({
            "case_id": case_id, "title": case_id, "kind": kind,
            "criterion_indices": [] if kind == "startup" else [1],
            "requires_model": False,
            "steps": [{
                "argv": [operation, "{scratch}/memory.txt"], "timeout_seconds": 30,
                "assertions": [
                    {"kind": "exit_code", "basis": "Invocation succeeds.", "expected": "0"},
                    {"kind": "stdout_contains", "basis": "Observe persisted state.",
                     "expected": expected},
                ],
            } for operation, expected in operations],
        }))

    cases = (
        case("startup", "startup", [("read", "empty")]),
        case("persist", "persistence", [("write", "saved"), ("read", "saved")]),
        case("isolated", "behavior", [("read", "empty")]),
    )
    acceptance_plan = SimpleNamespace(
        **snapshot, request_digest=fingerprint(request),
        project_plan_digest=fingerprint(snapshot), criteria=(request,),
        draft=SimpleNamespace(launch="script", fixtures=(), cases=cases),
        model_dump=lambda **kwargs: {"cases": [c.model_dump(mode="json") for c in cases]},
    )

    class NoDependencies:
        @contextmanager
        def prepare(self, manifest):
            assert not manifest.requirements
            yield SimpleNamespace(wheelhouse=tmp_path)

    runner = AgentAcceptanceRunner()
    runner.manager = SandboxWorkspaceManager(tmp_path / "runner")
    runner.installer = NoDependencies()
    report = runner.run(
        request=request, project_plan=project_plan,
        acceptance_plan=acceptance_plan, files=files,
    )
    assert report.passed, report.to_payload()
    assert [c.case_id for c in report.cases] == ["startup", "persist", "isolated"]
    assert runner.manager.active_count == 0
