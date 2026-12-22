from __future__ import annotations

from copy import deepcopy

import pytest

from backend.app.agents.generator.adaptive_repair_policy import (
    RepairAction,
    RepairReason,
)
from backend.app.agents.generator.autonomous_project_generator import (
    AutonomousProjectGenerationError,
    AutonomousProjectGenerator,
)
from backend.app.agents.generator.generation_failure import (
    GenerationFailureKind,
)
from backend.app.agents.generator.project_dependency_graph import (
    ProjectDependencyGraph,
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

REQUEST = "Build an Agent that converts text to uppercase."

VALID_LOGIC = "def run(user_input: str) -> str:\n    return user_input.upper()\n"

INVALID_NAME = "def run(user_input: str) -> str:\n    return undefined_value\n"

INVALID_SYNTAX = "def run(user_input: str) -> str:\n    return (\n"

INVALID_DEPENDENCY = (
    "import requests\n\ndef run(user_input: str) -> str:\n    return user_input.upper()\n"
)

VALID_MAIN = (
    "from custom_logic import run\n"
    "\n"
    "def main():\n"
    "    print(run(input()))\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    main()\n"
)

INVALID_MAIN = "from custom_logic import run\n\ndef main():\n    print(run(undefined_input))\n"

VALID_TEST = "from custom_logic import run\n\ndef test_run():\n    assert run('hello') == 'HELLO'\n"

SOURCES = {
    "custom_logic.py": VALID_LOGIC,
    "main.py": VALID_MAIN,
    "tests/test_custom_logic.py": VALID_TEST,
    "README.md": "# Custom Agent\n\nRun main.py.",
}


@pytest.fixture
def project_plan(model_project_plan):
    return ProjectPlan.model_validate(model_project_plan)


@pytest.fixture
def revised_plan(project_plan):
    payload = project_plan.model_dump(mode="json")

    payload["architecture_summary"] += " Use only the Python standard library."

    for file in payload["files"]:
        if file["path"] == "custom_logic.py":
            file["implementation_requirements"].append("Do not import external packages.")

    return ProjectPlan.model_validate(payload)


def response(path, content):
    return {
        "path": path,
        "content": content,
    }


def make_round_responses(
    project_plan,
    *,
    overrides=None,
    stop_at=None,
):
    """Build FakeLLM file responses in generation order.

    When ``stop_at`` is set, also emit responses for files that the generator
    would still attempt after that failure (siblings that are not transitive
    dependents of the failed path). Plan-repair payloads must come after those
    leftover independent-file calls.
    """

    overrides = overrides or {}

    responses = []

    graph = ProjectDependencyGraph(project_plan)
    emitted: set[str] = set()

    for path in graph.generation_order:
        contents = overrides.get(
            path,
            [SOURCES[path]],
        )

        responses.extend(response(path, content) for content in contents)
        emitted.add(path)

        if path == stop_at:
            blocked = {path, *graph.transitive_dependents(path)}
            for leftover in graph.generation_order:
                if leftover in emitted or leftover in blocked:
                    continue
                leftover_contents = overrides.get(
                    leftover,
                    [SOURCES[leftover]],
                )
                responses.extend(response(leftover, content) for content in leftover_contents)
                emitted.add(leftover)
            break

    return responses


def generate(
    client,
    project_plan,
    development_plan,
    agent_spec,
    **options,
):
    settings = {
        "enable_adaptive_repair": True,
        "max_attempts_per_file": 1,
        "max_plan_repair_attempts": 1,
        "max_file_repairs": 1,
        "max_plan_repairs": 2,
        "max_total_repairs": 3,
    }

    settings.update(options)

    generator = AutonomousProjectGenerator(
        client,
        **settings,
    )

    return generator.generate(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=project_plan,
    )


def test_complete_project_without_repair(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(make_round_responses(project_plan))

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete
    assert result.adaptive_repair_enabled
    assert result.generation_rounds == 1
    assert result.total_repair_count == 0
    assert result.failure_history == ()
    assert result.decision_history == ()

    assert len(client.calls) == project_plan.file_count


@pytest.mark.parametrize(
    "invalid_source",
    [
        INVALID_NAME,
        INVALID_SYNTAX,
    ],
)
def test_real_local_file_recovery(
    project_plan,
    development_plan,
    agent_spec,
    invalid_source,
):
    client = FakeLLMClient(
        make_round_responses(
            project_plan,
            overrides={
                "custom_logic.py": [
                    invalid_source,
                    VALID_LOGIC,
                ],
            },
        )
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete
    assert result.generation_rounds == 1
    assert result.local_repair_count == 1
    assert result.repair_count == 0
    assert result.total_repair_count == 1

    assert result.recovered_files == ("custom_logic.py",)

    assert result.project.files["custom_logic.py"] == VALID_LOGIC

    assert len(result.failure_history) == 1

    record = result.decision_history[0]

    assert record.action == RepairAction.REPAIR_FILE
    assert record.authorized

    assert len(client.calls) == project_plan.file_count + 1


def test_local_recovery_preserves_dependencies(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_round_responses(
            project_plan,
            overrides={
                "main.py": [
                    INVALID_MAIN,
                    VALID_MAIN,
                ],
            },
        )
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete

    assert result.recovered_files == ("main.py",)

    assert result.project.files["custom_logic.py"] == VALID_LOGIC

    failure = result.failure_history[0]

    assert failure.failed_path == "main.py"

    assert "custom_logic.py" in failure.completed_files

    assert any(
        snapshot.path == "custom_logic.py" and snapshot.source == VALID_LOGIC
        for snapshot in failure.completed_sources
    )

    assert len(client.calls) == project_plan.file_count + 1


def test_local_recovery_attempt_statistics(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient(
        make_round_responses(
            project_plan,
            overrides={
                "custom_logic.py": [
                    INVALID_NAME,
                    INVALID_NAME,
                    VALID_LOGIC,
                ],
            },
        )
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
        max_attempts_per_file=2,
    )

    assert result.is_complete

    record = next(item for item in result.project.records if item.path == "custom_logic.py")

    assert record.attempts == 3
    assert record.retry_count == 2
    assert record.recovery_count == 1

    assert result.project.total_attempts == len(client.calls)


def test_real_plan_repair(
    project_plan,
    revised_plan,
    development_plan,
    agent_spec,
):
    first_round = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_DEPENDENCY,
            ],
        },
        stop_at="custom_logic.py",
    )

    second_round = make_round_responses(revised_plan)

    client = FakeLLMClient(
        [
            *first_round,
            revised_plan.model_dump(mode="json"),
            *second_round,
        ]
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete
    assert result.generation_rounds == 2
    assert result.repair_count == 1
    assert result.local_repair_count == 0
    assert result.total_repair_count == 1

    assert result.original_plan == project_plan
    assert result.final_plan == revised_plan

    assert len(result.failure_history) == 1
    assert len(result.decision_history) == 1

    assert result.decision_history[0].action == RepairAction.REPAIR_PLAN

    assert len(client.calls) == len(first_round) + 1 + len(second_round)


def test_plan_repair_then_local_recovery(
    project_plan,
    revised_plan,
    development_plan,
    agent_spec,
):
    first_round = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_DEPENDENCY,
            ],
        },
        stop_at="custom_logic.py",
    )

    second_round = make_round_responses(
        revised_plan,
        overrides={
            "main.py": [
                INVALID_MAIN,
                VALID_MAIN,
            ],
        },
    )

    client = FakeLLMClient(
        [
            *first_round,
            revised_plan.model_dump(mode="json"),
            *second_round,
        ]
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete
    assert result.generation_rounds == 2
    assert result.repair_count == 1
    assert result.local_repair_count == 1
    assert result.total_repair_count == 2

    assert result.recovered_files == ("main.py",)

    assert result.repair_budget.remaining_total_repairs == 1

    assert [record.action for record in result.decision_history] == [
        RepairAction.REPAIR_PLAN,
        RepairAction.REPAIR_FILE,
    ]

    assert [record.generation_round for record in result.decision_history] == [1, 2]

    assert len(client.calls) == len(first_round) + 1 + len(second_round)


def test_failed_local_recovery_escalates_to_plan(
    project_plan,
    revised_plan,
    development_plan,
    agent_spec,
):
    first_round = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_NAME,
                INVALID_DEPENDENCY,
            ],
        },
        stop_at="custom_logic.py",
    )

    second_round = make_round_responses(revised_plan)

    client = FakeLLMClient(
        [
            *first_round,
            revised_plan.model_dump(mode="json"),
            *second_round,
        ]
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete
    assert result.generation_rounds == 2

    assert result.local_repair_count == 1
    assert result.repair_count == 1
    assert result.total_repair_count == 2

    assert result.recovered_files == ()

    assert len(result.failure_history) == 2

    assert [record.action for record in result.decision_history] == [
        RepairAction.REPAIR_FILE,
        RepairAction.REPAIR_PLAN,
    ]


def test_failed_local_recovery_aborts(
    project_plan,
    development_plan,
    agent_spec,
):
    responses = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_NAME,
                INVALID_SYNTAX,
            ],
        },
        stop_at="custom_logic.py",
    )

    client = FakeLLMClient(responses)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    error = caught.value

    assert error.generation_rounds == 1
    assert error.local_repair_count == 1
    assert error.repair_count == 0

    assert len(error.failure_history) == 2

    assert error.last_decision.action == RepairAction.ABORT

    assert len(client.calls) == len(responses)


def test_shared_budget_blocks_plan_escalation(
    project_plan,
    development_plan,
    agent_spec,
):
    responses = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_NAME,
                INVALID_DEPENDENCY,
            ],
        },
        stop_at="custom_logic.py",
    )

    client = FakeLLMClient(responses)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            max_total_repairs=1,
        )

    error = caught.value

    assert error.total_repair_count == 1

    assert error.repair_budget.exhausted

    assert error.last_decision.decision.reason == RepairReason.TOTAL_BUDGET_EXHAUSTED

    assert len(client.calls) == len(responses)


def test_local_budget_exhaustion(
    project_plan,
    development_plan,
    agent_spec,
):
    responses = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_NAME,
                VALID_LOGIC,
            ],
            "main.py": [
                INVALID_MAIN,
            ],
        },
        stop_at="main.py",
    )

    client = FakeLLMClient(responses)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    error = caught.value

    assert error.local_repair_count == 1
    assert error.repair_count == 0

    assert error.last_decision.decision.reason == RepairReason.ACTION_BUDGET_EXHAUSTED

    assert len(client.calls) == len(responses)


def test_model_failure_aborts_without_repair(
    project_plan,
    development_plan,
    agent_spec,
):
    client = FakeLLMClient([RuntimeError("Model unavailable.")])

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    error = caught.value

    assert error.total_repair_count == 0

    assert error.last_failure.kind == GenerationFailureKind.MODEL_REQUEST

    assert error.last_decision.decision.reason == RepairReason.INFRASTRUCTURE_FAILURE

    # Fail-soft generation still attempts independent siblings after the first
    # model failure; only assert we did not enter adaptive repair.
    assert len(client.calls) >= 1


def test_zero_budget_prevents_extra_model_calls(
    project_plan,
    development_plan,
    agent_spec,
):
    responses = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_NAME,
            ],
        },
        stop_at="custom_logic.py",
    )

    client = FakeLLMClient(responses)

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
            max_total_repairs=0,
        )

    assert caught.value.total_repair_count == 0

    assert len(client.calls) == len(responses)


def test_invalid_plan_repair_preserves_evidence(
    project_plan,
    development_plan,
    agent_spec,
):
    first_round = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_DEPENDENCY,
            ],
        },
        stop_at="custom_logic.py",
    )

    client = FakeLLMClient(
        [
            *first_round,
            {"invalid": "project plan"},
        ]
    )

    with pytest.raises(AutonomousProjectGenerationError) as caught:
        generate(
            client,
            project_plan,
            development_plan,
            agent_spec,
        )

    error = caught.value

    assert error.repair_count == 0
    assert error.total_repair_count == 1

    assert error.repair_budget.plan_repairs_used == 1

    assert len(error.failure_history) == 1

    assert error.last_decision.action == RepairAction.REPAIR_PLAN

    assert len(client.calls) == len(first_round) + 1


def test_original_inputs_are_not_modified(
    project_plan,
    revised_plan,
    development_plan,
    agent_spec,
):
    original_snapshot = project_plan.model_dump(mode="json")

    development_snapshot = deepcopy(development_plan)

    spec_snapshot = deepcopy(agent_spec)

    first_round = make_round_responses(
        project_plan,
        overrides={
            "custom_logic.py": [
                INVALID_DEPENDENCY,
            ],
        },
        stop_at="custom_logic.py",
    )

    client = FakeLLMClient(
        [
            *first_round,
            revised_plan.model_dump(mode="json"),
            *make_round_responses(revised_plan),
        ]
    )

    result = generate(
        client,
        project_plan,
        development_plan,
        agent_spec,
    )

    assert result.is_complete

    assert project_plan.model_dump(mode="json") == original_snapshot

    assert development_plan == development_snapshot
    assert agent_spec == spec_snapshot

