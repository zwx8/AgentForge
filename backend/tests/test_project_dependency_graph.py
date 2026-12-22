from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.project_dependency_graph import (
    CircularDependencyError,
    GenerationBatch,
    ProjectDependencyError,
    ProjectDependencyGraph,
)
from backend.app.agents.generator.project_planning_service import (
    ProjectPlanningError,
    ProjectPlanningService,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    FakeLLMClient,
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


def make_file(
    path,
    dependencies=None,
    kind="source",
):
    return {
        "path": path,
        "kind": kind,
        "purpose": f"Implement {path}.",
        "implementation_requirements": [f"Complete the implementation of {path}."],
        "depends_on": dependencies or [],
    }


def make_plan(files):
    return ProjectPlan.model_validate(
        {
            "schema_version": "1.0",
            "project_name": "dependency_test_agent",
            "description": "Test engineering dependencies.",
            "architecture_summary": ("A dynamically planned Python project."),
            "entrypoint": "main.py",
            "files": files,
            "dependencies": [],
            "acceptance_criteria": ["Application starts successfully."],
        }
    )


@pytest.fixture
def graph_plan():
    return make_plan(
        [
            make_file(
                "main.py",
                ["agent.py"],
            ),
            make_file(
                "agent.py",
                ["business.py", "config.py"],
            ),
            make_file(
                "business.py",
                ["storage.py", "config.py"],
            ),
            make_file("storage.py"),
            make_file("config.py"),
            make_file(
                "tests/test_agent.py",
                ["agent.py"],
                kind="test",
            ),
            make_file(
                "README.md",
                kind="documentation",
            ),
        ]
    )


@pytest.fixture
def graph(graph_plan):
    return ProjectDependencyGraph(graph_plan)


def test_graph_file_count(graph):
    assert graph.file_count == 7


def test_graph_edge_count(graph):
    assert graph.edge_count == 6


def test_graph_file_paths(graph):
    assert graph.file_paths == (
        "main.py",
        "agent.py",
        "business.py",
        "storage.py",
        "config.py",
        "tests/test_agent.py",
        "README.md",
    )


def test_root_files(graph):
    assert graph.root_files == (
        "storage.py",
        "config.py",
        "README.md",
    )


def test_leaf_files(graph):
    assert graph.leaf_files == (
        "main.py",
        "tests/test_agent.py",
        "README.md",
    )


def test_generation_order(graph):
    assert graph.generation_order == (
        "storage.py",
        "config.py",
        "README.md",
        "business.py",
        "agent.py",
        "main.py",
        "tests/test_agent.py",
    )


def test_generation_order_respects_dependencies(graph):
    positions = {path: index for index, path in enumerate(graph.generation_order)}

    for path in graph.file_paths:
        for dependency in graph.direct_dependencies(path):
            assert positions[dependency] < positions[path]


def test_generation_order_contains_every_file_once(graph):
    order = graph.generation_order

    assert len(order) == graph.file_count
    assert len(set(order)) == graph.file_count

    assert set(order) == set(graph.file_paths)


def test_generation_batches(graph):
    assert graph.generation_batches == (
        GenerationBatch(
            index=1,
            files=(
                "storage.py",
                "config.py",
                "README.md",
            ),
        ),
        GenerationBatch(
            index=2,
            files=("business.py",),
        ),
        GenerationBatch(
            index=3,
            files=("agent.py",),
        ),
        GenerationBatch(
            index=4,
            files=(
                "main.py",
                "tests/test_agent.py",
            ),
        ),
    )


def test_batch_file_count(graph):
    assert graph.generation_batches[0].file_count == 3


def test_batch_dependencies_are_ready(graph):
    completed = set()

    for batch in graph.generation_batches:
        for path in batch.files:
            dependencies = set(graph.direct_dependencies(path))

            assert dependencies <= completed

        completed.update(batch.files)

    assert completed == set(graph.file_paths)


def test_direct_dependencies(graph):
    assert graph.direct_dependencies("agent.py") == (
        "business.py",
        "config.py",
    )


def test_direct_dependents(graph):
    assert graph.direct_dependents("config.py") == (
        "agent.py",
        "business.py",
    )


def test_transitive_dependencies(graph):
    assert graph.transitive_dependencies("main.py") == (
        "storage.py",
        "config.py",
        "business.py",
        "agent.py",
    )


def test_transitive_dependents(graph):
    assert graph.transitive_dependents("config.py") == (
        "business.py",
        "agent.py",
        "main.py",
        "tests/test_agent.py",
    )


def test_root_has_no_dependencies(graph):
    assert graph.direct_dependencies("storage.py") == ()
    assert graph.transitive_dependencies("storage.py") == ()


def test_leaf_has_no_dependents(graph):
    assert graph.direct_dependents("main.py") == ()
    assert graph.transitive_dependents("main.py") == ()


def test_disconnected_file(graph):
    assert graph.transitive_dependencies("README.md") == ()
    assert graph.transitive_dependents("README.md") == ()


def test_get_file(graph):
    file = graph.get_file("agent.py")

    assert file.path == "agent.py"

    assert file.depends_on == [
        "business.py",
        "config.py",
    ]


def test_get_file_returns_independent_copy(graph):
    file = graph.get_file("agent.py")

    file.depends_on.clear()

    assert graph.direct_dependencies("agent.py") == (
        "business.py",
        "config.py",
    )


def test_generation_tasks(graph):
    tasks = graph.generation_tasks()

    assert tuple(task.path for task in tasks) == graph.generation_order


def test_generation_tasks_are_independent(graph):
    tasks = graph.generation_tasks()

    tasks[0].purpose = "Modified purpose."

    assert graph.get_file(tasks[0].path).purpose != "Modified purpose."


def test_graph_snapshots_input_plan(graph_plan):
    graph = ProjectDependencyGraph(graph_plan)

    graph_plan.files.clear()

    assert graph.file_count == 7
    assert len(graph.generation_order) == 7


def test_deterministic_generation_order(graph_plan):
    first = ProjectDependencyGraph(graph_plan)
    second = ProjectDependencyGraph(graph_plan)

    assert first.generation_order == second.generation_order

    assert first.generation_batches == second.generation_batches


@pytest.mark.parametrize(
    "method_name",
    [
        "get_file",
        "direct_dependencies",
        "direct_dependents",
        "transitive_dependencies",
        "transitive_dependents",
    ],
)
def test_unknown_file_rejected(graph, method_name):
    method = getattr(graph, method_name)

    with pytest.raises(
        ProjectDependencyError,
        match="Unknown project file",
    ):
        method("missing.py")


def test_invalid_graph_input():
    with pytest.raises(TypeError):
        ProjectDependencyGraph({})


def test_invalid_path_type(graph):
    with pytest.raises(TypeError):
        graph.get_file(None)


def test_single_file_project():
    plan = make_plan([make_file("main.py")])

    graph = ProjectDependencyGraph(plan)

    assert graph.generation_order == ("main.py",)
    assert graph.edge_count == 0

    assert graph.generation_batches == (
        GenerationBatch(
            index=1,
            files=("main.py",),
        ),
    )


def test_all_independent_files():
    plan = make_plan(
        [
            make_file("main.py"),
            make_file("custom.py"),
            make_file("README.md", kind="documentation"),
        ]
    )

    graph = ProjectDependencyGraph(plan)

    assert len(graph.generation_batches) == 1

    assert graph.generation_order == (
        "main.py",
        "custom.py",
        "README.md",
    )


def test_linear_dependency_chain():
    plan = make_plan(
        [
            make_file("main.py", ["a.py"]),
            make_file("a.py", ["b.py"]),
            make_file("b.py", ["c.py"]),
            make_file("c.py"),
        ]
    )

    graph = ProjectDependencyGraph(plan)

    assert graph.generation_order == (
        "c.py",
        "b.py",
        "a.py",
        "main.py",
    )

    assert len(graph.generation_batches) == 4


def test_diamond_dependency_graph():
    plan = make_plan(
        [
            make_file(
                "main.py",
                ["left.py", "right.py"],
            ),
            make_file("left.py", ["base.py"]),
            make_file("right.py", ["base.py"]),
            make_file("base.py"),
        ]
    )

    graph = ProjectDependencyGraph(plan)

    assert graph.generation_order == (
        "base.py",
        "left.py",
        "right.py",
        "main.py",
    )

    assert graph.transitive_dependencies("main.py") == (
        "base.py",
        "left.py",
        "right.py",
    )


def test_two_file_cycle_rejected():
    plan = make_plan(
        [
            make_file("main.py", ["agent.py"]),
            make_file("agent.py", ["main.py"]),
        ]
    )

    with pytest.raises(
        CircularDependencyError,
        match="Circular file dependency detected",
    ) as exc:
        ProjectDependencyGraph(plan)

    assert exc.value.cycle == (
        "main.py",
        "agent.py",
        "main.py",
    )


def test_three_file_cycle_rejected():
    plan = make_plan(
        [
            make_file("main.py", ["agent.py"]),
            make_file("agent.py", ["config.py"]),
            make_file("config.py", ["main.py"]),
        ]
    )

    with pytest.raises(CircularDependencyError) as exc:
        ProjectDependencyGraph(plan)

    assert exc.value.cycle == (
        "main.py",
        "agent.py",
        "config.py",
        "main.py",
    )


def test_disconnected_cycle_rejected():
    plan = make_plan(
        [
            make_file("main.py"),
            make_file("a.py", ["b.py"]),
            make_file("b.py", ["a.py"]),
        ]
    )

    with pytest.raises(CircularDependencyError):
        ProjectDependencyGraph(plan)


def test_cycle_with_non_cyclic_prefix():
    plan = make_plan(
        [
            make_file("main.py", ["a.py"]),
            make_file("a.py", ["b.py"]),
            make_file("b.py", ["c.py"]),
            make_file("c.py", ["b.py"]),
        ]
    )

    with pytest.raises(CircularDependencyError) as exc:
        ProjectDependencyGraph(plan)

    assert exc.value.cycle == (
        "b.py",
        "c.py",
        "b.py",
    )


def test_maximum_length_dependency_chain():
    files = [make_file("main.py", ["module_1.py"])]

    for index in range(1, 50):
        dependencies = [f"module_{index + 1}.py"] if index < 49 else []

        files.append(
            make_file(
                f"module_{index}.py",
                dependencies,
            )
        )

    graph = ProjectDependencyGraph(make_plan(files))

    assert graph.file_count == 50
    assert graph.edge_count == 49

    assert graph.generation_order[0] == ("module_49.py")

    assert graph.generation_order[-1] == "main.py"
    assert len(graph.generation_batches) == 50


@pytest.mark.parametrize(
    "custom_module",
    [
        "hybrid_retriever.py",
        "persistent_memory.py",
        "multi_agent_coordinator.py",
        "scientific_solver.py",
        "unknown_domain_engine.py",
    ],
)
def test_arbitrary_application_dependencies(
    custom_module,
):
    plan = make_plan(
        [
            make_file("main.py", [custom_module]),
            make_file(custom_module, ["config.py"]),
            make_file("config.py"),
        ]
    )

    graph = ProjectDependencyGraph(plan)

    assert graph.generation_order == (
        "config.py",
        custom_module,
        "main.py",
    )


def test_planning_service_retries_cycle(
    agent_spec,
    development_plan,
    model_project_plan,
):
    cyclic = deepcopy(model_project_plan)

    cyclic["files"][1]["depends_on"] = ["main.py"]

    client = FakeLLMClient(
        [
            cyclic,
            {
                "replace_files": [
                    deepcopy(model_project_plan["files"][1])
                ]
            },
        ]
    )

    result = ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    assert isinstance(result, ProjectPlan)
    assert len(client.calls) == 2

    payload = json.loads(client.calls[1]["messages"][1]["content"])

    feedback = payload["previous_validation_feedback"]

    assert "Circular file dependency detected" in feedback

    assert "main.py" in feedback
    assert "custom_logic.py" in feedback

    graph = ProjectDependencyGraph(result)

    assert graph.file_count == 4


def test_planning_service_rejects_unresolved_cycle(
    agent_spec,
    development_plan,
    model_project_plan,
):
    cyclic = deepcopy(model_project_plan)

    cyclic["files"][1]["depends_on"] = ["main.py"]

    unresolved_file = deepcopy(cyclic["files"][1])
    unresolved_file["purpose"] += " Revised file purpose."

    client = FakeLLMClient(
        [
            cyclic,
            {
                "replace_files": [
                    unresolved_file
                ]
            },
        ]
    )

    service = ProjectPlanningService(
        client,
        max_attempts=2,
    )

    with pytest.raises(ProjectPlanningError) as exc:
        service.generate(
            request="Build a custom Agent.",
            plan=development_plan,
            agent_spec=agent_spec,
        )

    assert len(client.calls) == 2

    assert isinstance(
        exc.value.__cause__,
        CircularDependencyError,
    )


def test_planning_service_accepts_acyclic_plan(
    agent_spec,
    development_plan,
    model_project_plan,
):
    client = FakeLLMClient([model_project_plan])

    result = ProjectPlanningService(client).generate(
        request="Build a custom Agent.",
        plan=development_plan,
        agent_spec=agent_spec,
    )

    graph = ProjectDependencyGraph(result)

    assert len(client.calls) == 1

    assert graph.generation_order == (
        "custom_logic.py",
        "README.md",
        "main.py",
        "tests/test_custom_logic.py",
    )
