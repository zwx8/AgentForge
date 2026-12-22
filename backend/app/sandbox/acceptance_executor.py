"""Offline CLI execution; only trusted platform code constructs Docker options."""
from pathlib import Path
from contextlib import contextmanager
from uuid import uuid4
import subprocess
import re
import json
import ast

from backend.app.sandbox.model_gateway import DockerModelRelay
from backend.app.sandbox.executor import DockerSandboxExecutor, SandboxExecutionError


_CASE_VOLUME = re.compile(r"agentforge-case-[0-9a-f]{32}")


@contextmanager
def managed_case_state(image="python:3.12-slim"):
    """Share bounded memory-backed state across one case's containers.

    Docker owns the volume; generated code never receives a host directory.
    The tmpfs driver bounds writes and rejects device files and execution.
    """
    name = f"agentforge-case-{uuid4().hex}"
    try:
        result = subprocess.run(
            ["docker", "volume", "create", "--driver", "local",
             "--opt", "type=tmpfs", "--opt", "device=tmpfs",
             "--opt", "o=size=128m,mode=1777,noexec,nosuid,nodev", name],
            capture_output=True, timeout=30, check=False, shell=False,
        )
        if result.returncode != 0:
            raise SandboxExecutionError("Unable to create acceptance case state.")
        # A local tmpfs volume is unmounted when its last container stops.
        # Keep one trusted, idle container attached between application steps.
        keeper = subprocess.run(
            ["docker", "run", "--detach", "--pull", "never", "--name", name,
             "--network", "none", "--read-only", "--user", "65534:65534",
             "--cap-drop", "ALL", "--security-opt", "no-new-privileges=true",
             "--memory", "32m", "--memory-swap", "32m", "--cpus", "0.1",
             "--pids-limit", "16", "--log-driver", "none",
             "--mount", f"type=volume,source={name},target=/scratch,volume-nocopy",
             "--entrypoint", "python", image, "-I", "-c",
             "import threading; threading.Event().wait()"],
            capture_output=True, timeout=30, check=False, shell=False,
        )
        if keeper.returncode != 0:
            raise SandboxExecutionError("Unable to retain acceptance case state.")
        yield name
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SandboxExecutionError("Acceptance case state unavailable.") from exc
    finally:
        try:
            DockerSandboxExecutor._remove_container(name)
        finally:
            try:
                cleanup = subprocess.run(
                    ["docker", "volume", "rm", "--force", name],
                    capture_output=True, timeout=30, check=False, shell=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise SandboxExecutionError("Unable to clean up acceptance case state.") from exc
            if cleanup.returncode != 0:
                raise SandboxExecutionError("Unable to clean up acceptance case state.")

# Shared across one case's step containers (managed_case_state mounts /scratch).
_SCRATCH_VECTOR_STORE_PATH = "/scratch/agentforge_vector_store.json"

_BOOTSTRAP = '''
import os, sys, json, subprocess
payload = json.loads(sys.argv[1])
requirements, command, model_enabled = payload[0], payload[1], payload[2]
gateway_model = payload[3] if len(payload) > 3 and isinstance(payload[3], str) else ""
persist_scratch = bool(payload[4]) if len(payload) > 4 else False
if model_enabled:
    import socket, time
    deadline = time.monotonic() + 15
    while True:
        try:
            with socket.create_connection(("127.0.0.1", 11434), timeout=0.5):
                break
        except OSError:
            if time.monotonic() >= deadline:
                sys.exit(91)
            time.sleep(0.2)
if requirements:
    result = subprocess.run([sys.executable, '-I', '-m', 'pip', '--isolated',
        '--disable-pip-version-check', '--no-cache-dir', 'install', '--quiet',
        '--no-index', '--find-links=/wheelhouse', '--prefer-binary',
        '--target=/dependencies', '--', *requirements], stdin=subprocess.DEVNULL,
        stdout=sys.stderr, check=False)
    if result.returncode:
        sys.exit(90)
env = os.environ.copy()
env['PYTHONPATH'] = '/dependencies:/workspace:/workspace/src'
if persist_scratch:
    # Cross-step RAG state lives on the shared /scratch volume — not /tmp
    # (each acceptance step is a new container; /tmp is private tmpfs).
    scratch_store = "/scratch/agentforge_vector_store.json"
    env["VECTOR_STORE_PATH"] = scratch_store
    env["VECTOR_STORE_FILE"] = scratch_store
    env["AGENT_VECTOR_STORE_PATH"] = scratch_store
if model_enabled:
    # Point common client SDKs at the platform ModelGateway relay (not cloud).
    env['OLLAMA_HOST'] = '127.0.0.1:11434'
    env['OLLAMA_BASE_URL'] = 'http://127.0.0.1:11434'
    env['OPENAI_BASE_URL'] = 'http://127.0.0.1:11434/v1'
    env['OPENAI_API_BASE'] = 'http://127.0.0.1:11434/v1'
    env['AGENT_BASE_URL'] = 'http://127.0.0.1:11434/v1'
    env.setdefault('OPENAI_API_KEY', 'agentforge-local')
    env.setdefault('OLLAMA_API_KEY', 'agentforge-local')
    if gateway_model:
        # Prefer env over agent_spec.json so wrong baked-in model names still hit the gateway.
        env['AGENT_MODEL'] = gateway_model
        env['OLLAMA_MODEL'] = gateway_model
        env['OPENAI_MODEL'] = gateway_model
        env['AGENTFORGE_TARGET_MODEL_NAME'] = gateway_model
        env.setdefault('MODEL_NAME', gateway_model)
    # RAG agents read EMBEDDING_MODEL separately from chat; gateway mocks both.
    embedding_model = (
        os.environ.get('AGENTFORGE_TARGET_EMBEDDING_MODEL_NAME', '').strip()
        or os.environ.get('AGENTFORGE_TARGET_EMBEDDING_MODEL', '').strip()
        or 'nomic-embed-text'
    )
    env.setdefault('EMBEDDING_MODEL', embedding_model)
    env.setdefault('AGENTFORGE_TARGET_EMBEDDING_MODEL_NAME', embedding_model)
os.execve(sys.executable, [sys.executable, '-P', *command], env)
'''


def build_acceptance_bootstrap_arg(
    requirements: list | tuple,
    invocation: list | tuple,
    *,
    model_enabled: bool,
    gateway_model: str | None = None,
    persist_scratch: bool = False,
) -> str:
    """JSON argv payload for the trusted acceptance bootstrap."""
    model_name = (gateway_model or "").strip() if model_enabled else ""
    return json.dumps(
        [
            list(requirements),
            list(invocation),
            bool(model_enabled),
            model_name,
            bool(persist_scratch),
        ],
        ensure_ascii=False,
    )

def resolve_launch(launch, entrypoint, files):
    """Preserve the requested mode unless relative imports require a package."""
    tree = ast.parse(files[entrypoint], filename=entrypoint)
    relative = any(isinstance(node, ast.ImportFrom) and node.level > 0
                   for node in ast.walk(tree))
    effective = 'module' if relative else launch
    if effective == 'module':
        parts = entrypoint.removesuffix('.py').split('/')
        if parts[0] == 'src':
            parts = parts[1:]
        if not parts or not all(p.isidentifier() for p in parts):
            raise ValueError('Unsupported module entrypoint.')
        if relative and len(parts) < 2:
            raise ValueError('Relative imports require a package entrypoint.')
    return effective


def resolve_invocation(launch: str, entrypoint: str, argv: list[str] | tuple[str, ...]) -> list[str]:
    """Map a draft step argv onto the python -P argument vector (no interpreter).

    Models often emit ``main.py …``, ``python -c …``, or ``pytest …``. Those must
    not be prefixed with the planned entrypoint or acceptance will never execute.
    """
    args = [str(item) for item in argv]
    # Empty argv = launch the planned entrypoint with no CLI args (no-subcommand
    # / missing-required-args proofs). Non-empty paths continue below.
    if not args:
        if launch == "script":
            return ["/workspace/" + entrypoint]
        if launch == "module":
            parts = entrypoint.removesuffix(".py").split("/")
            if parts[0] == "src":
                parts = parts[1:]
            if not parts or not all(part.isidentifier() for part in parts):
                raise ValueError("Unsupported module entrypoint.")
            return ["-m", ".".join(parts)]
        raise ValueError("Unsupported launch mode.")

    head = args[0].casefold()
    # Standalone python -c probes (README / scratch JSON read-back).
    if len(args) >= 3 and head in {"python", "python3", "py"} and args[1] == "-c":
        return ["-c", args[2], *args[3:]]
    if len(args) >= 2 and args[0] == "-c":
        return ["-c", args[1], *args[2:]]

    # Pytest invoked as its own process (not via the project entrypoint).
    if head in {"pytest", "py.test"}:
        return ["-m", "pytest", *args[1:]]
    if len(args) >= 2 and args[0] == "-m" and args[1].casefold() in {"pytest", "py.test"}:
        return ["-m", "pytest", *args[2:]]

    # Drop redundant interpreter / entrypoint prefixes models sprinkle into argv.
    entry_name = entrypoint.rsplit("/", 1)[-1]
    while args:
        token = args[0]
        token_cf = token.casefold().lstrip("./")
        if token_cf in {"python", "python3", "py"}:
            args = args[1:]
            continue
        if (
            token == entrypoint
            or token == entry_name
            or token_cf == entry_name.casefold()
            or token_cf == entrypoint.casefold()
        ):
            args = args[1:]
            continue
        break

    if launch == "script":
        return ["/workspace/" + entrypoint, *args]
    if launch == "module":
        parts = entrypoint.removesuffix(".py").split("/")
        if parts[0] == "src":
            parts = parts[1:]
        if not parts or not all(part.isidentifier() for part in parts):
            raise ValueError("Unsupported module entrypoint.")
        return ["-m", ".".join(parts), *args]
    raise ValueError("Unsupported launch mode.")


class DockerAcceptanceExecutor(DockerSandboxExecutor):
    def __init__(self, config, *, wheelhouse: Path, fixtures: Path, gateway=None, case_state=None):
        super().__init__(config)
        if case_state is not None and (not isinstance(case_state, str) or not _CASE_VOLUME.fullmatch(case_state)):
            raise SandboxExecutionError("Invalid acceptance case state identity.")
        self._case_state = case_state
        self._wheelhouse = wheelhouse.resolve()
        self._fixtures = fixtures.resolve()
        self.gateway = gateway
        self.relay = None

    def _execution_started(self, container_name):
        if self.gateway is not None:
            self.relay = DockerModelRelay(self.gateway, container_name, self._config.timeout_seconds)

    def _execution_finished(self):
        if self.relay is not None:
            self.relay.close()

    def _build_docker_command(self, *, workspace, command, container_name):
        args = super()._build_docker_command(workspace=workspace, command=command,
                                             container_name=container_name)
        mounts = []
        for source, target in ((self._wheelhouse, '/wheelhouse'), (self._fixtures, '/fixtures')):
            if not source.is_dir() or any(c in str(source) for c in ',"'):
                raise SandboxExecutionError('Invalid acceptance mount.')
            mounts += ['--mount', f'type=bind,source={source},target={target},readonly']
        if self._case_state is not None:
            mounts += ['--mount', f'type=volume,source={self._case_state},target=/scratch,volume-nocopy']
        index = args.index('--entrypoint')
        args[index:index] = mounts + ['--tmpfs', '/dependencies:rw,exec,nosuid,nodev,size=512m,mode=1777']
        return args

    def run_step(self, workspace, *, launch, entrypoint, step, requirements):
        if any('{scratch}' in a for a in step.argv) and self._case_state is None:
            raise SandboxExecutionError("Scratch arguments require managed case state.")
        argv = [a.replace('{fixtures}', '/fixtures').replace('{scratch}', '/scratch') for a in step.argv]
        invocation = resolve_invocation(launch, entrypoint, argv)
        gateway_model = None
        if self.gateway is not None:
            gateway_model = getattr(self.gateway, "model", None)
            if not gateway_model:
                try:
                    from backend.app.sandbox.model_gateway import get_gateway_model

                    gateway_model = get_gateway_model()
                except Exception:
                    gateway_model = None
        command = [
            "python",
            "-I",
            "-c",
            _BOOTSTRAP,
            build_acceptance_bootstrap_arg(
                requirements,
                invocation,
                model_enabled=self.gateway is not None,
                gateway_model=gateway_model,
                persist_scratch=self._case_state is not None,
            ),
        ]
        return self.execute(workspace, command, stdin=step.stdin)
