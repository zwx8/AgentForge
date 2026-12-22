from __future__ import annotations

import json

import pytest

from backend.app.agents.generator.adaptive_repair_policy import RepairAction, RepairReason
from backend.app.agents.generator.autonomous_project_generator import (
    AutonomousProjectGenerationError,
    AutonomousProjectGenerator,
)
from backend.app.agents.generator.project_planning_service import (
    ProjectPlanningError,
    ProjectPlanningService,
)
from backend.tests.test_adaptive_repair_integration import (
    INVALID_DEPENDENCY,
    INVALID_MAIN,
    INVALID_NAME,
    INVALID_SYNTAX,
    REQUEST,
    SOURCES,
    make_round_responses,
)
from backend.tests.test_adaptive_repair_integration import project_plan as project_plan
from backend.tests.test_adaptive_repair_integration import revised_plan as revised_plan
from backend.tests.test_project_plan_validation import (
    clean_review,
    invalid_interface_plan,
    issue_review,
)
from backend.tests.test_project_planning_service import FakeLLMClient
from backend.tests.test_project_planning_service import agent_spec as agent_spec
from backend.tests.test_project_planning_service import development_plan as development_plan
from backend.tests.test_project_planning_service import model_project_plan as model_project_plan


def dump(plan):
    return plan.model_dump(mode="json")


def payloads(client):
    return [json.loads(call["messages"][1]["content"]) for call in client.calls]


def run_pipeline(client, development_plan, agent_spec, **options):
    plan = ProjectPlanningService(
        client, enable_semantic_review=True, max_attempts=2, max_review_attempts=2
    ).generate(request=REQUEST, plan=development_plan, agent_spec=agent_spec)
    settings = {
        "enable_adaptive_repair": True,
        "enable_semantic_review": True,
        "max_attempts_per_file": 1,
        "max_plan_repair_attempts": 2,
        "max_file_repairs": 1,
        "max_plan_repairs": 2,
        "max_total_repairs": 3,
    }
    settings.update(options)
    return AutonomousProjectGenerator(client, **settings).generate(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=plan,
    )


def assert_project(result, plan):
    assert result.is_complete
    assert result.final_plan == plan
    assert result.project.files == SOURCES
    assert result.file_count == plan.file_count


def failed_round(plan, source=INVALID_DEPENDENCY):
    return make_round_responses(
        plan, overrides={"custom_logic.py": [source]}, stop_at="custom_logic.py"
    )


@pytest.mark.parametrize("mode", ["normal", "warning", "interface", "semantic", "review_retry"])
def test_initial_plan_to_delivery(project_plan, revised_plan, development_plan, agent_spec, mode):
    accepted = project_plan
    if mode == "interface":
        prefix = [dump(invalid_interface_plan(project_plan)), {"replace_files": [f for f in dump(project_plan)["files"] if f["path"] == "custom_logic.py"]}, clean_review()]
    elif mode == "semantic":
        accepted = revised_plan

        original = dump(project_plan)
        corrected = dump(accepted)

        repair = {
            "replace_files": [
                f for f in corrected["files"]
                if f not in original["files"]
            ]
        }

        for field in (
                "description",
                "architecture_summary",
                "entrypoint",
                "dependencies",
                "acceptance_criteria",
        ):
            if original[field] != corrected[field]:
                repair[field] = corrected[field]

        prefix = [
            original,
            issue_review(),
            repair,
            clean_review(),
        ]
    elif mode == "review_retry":
        prefix = [dump(project_plan), {}, clean_review()]
    else:
        prefix = [
            dump(project_plan),
            issue_review("warning") if mode == "warning" else clean_review(),
        ]
    responses = prefix + make_round_responses(accepted)
    client = FakeLLMClient(responses)
    result = run_pipeline(client, development_plan, agent_spec)

    assert result.is_complete
    assert result.original_plan == accepted
    assert result.final_plan == accepted
    assert result.generation_rounds == 1
    assert result.total_repair_count == 0
    assert result.project.file_count == accepted.file_count
    assert len(client.calls) == len(responses)


@pytest.mark.parametrize("mode", ["interface", "semantic", "unavailable"])
def test_initial_failure_stops_pipeline(project_plan, development_plan, agent_spec, mode):
    if mode == "interface":
        responses = [dump(invalid_interface_plan(project_plan)), {"description": "Still inconsistent."}]
    elif mode == "semantic":
        responses = [dump(project_plan), issue_review(), {"description": "Still incomplete."}, issue_review()]
    else:
        responses = [dump(project_plan), RuntimeError("Reviewer unavailable.")]
    client = FakeLLMClient(responses)
    with pytest.raises(ProjectPlanningError):
        run_pipeline(client, development_plan, agent_spec)
    assert len(client.calls) == len(responses)
    assert all("target_file" not in payload for payload in payloads(client))


@pytest.mark.parametrize("source", [INVALID_NAME, INVALID_SYNTAX])
def test_pipeline_local_recovery(project_plan, development_plan, agent_spec, source):
    responses = [dump(project_plan), clean_review()] + make_round_responses(
        project_plan, overrides={"custom_logic.py": [source, SOURCES["custom_logic.py"]]}
    )
    client = FakeLLMClient(responses)
    result = run_pipeline(client, development_plan, agent_spec)
    assert_project(result, project_plan)
    assert result.generation_rounds == 1
    assert result.local_repair_count == 1
    assert result.repair_count == 0
    assert result.total_repair_count == 1
    assert result.recovered_files == ("custom_logic.py",)
    assert result.decision_history[0].action == RepairAction.REPAIR_FILE
    assert len(client.calls) == len(responses)


@pytest.mark.parametrize(
    "mode", ["normal", "warning", "interface", "semantic", "review_retry", "combined"]
)
def test_pipeline_plan_repair(project_plan, revised_plan, development_plan, agent_spec, mode):
    initial = [dump(project_plan), clean_review()]
    first = failed_round(project_plan)
    candidate = dump(revised_plan)
    if mode == "interface":
        repair = [dump(invalid_interface_plan(revised_plan)), candidate, clean_review()]
    elif mode == "semantic":
        repair = [candidate, issue_review(), candidate, clean_review()]
    elif mode == "review_retry":
        repair = [candidate, {}, clean_review()]
    else:
        repair = [candidate, issue_review("warning") if mode == "warning" else clean_review()]
    overrides = {"main.py": [INVALID_MAIN, SOURCES["main.py"]]} if mode == "combined" else None
    second = make_round_responses(revised_plan, overrides=overrides)
    responses = initial + first + repair + second
    client = FakeLLMClient(responses)
    result = run_pipeline(client, development_plan, agent_spec)
    assert_project(result, revised_plan)
    assert result.original_plan == project_plan
    assert result.generation_rounds == 2
    assert result.repair_count == 1
    assert result.local_repair_count == int(mode == "combined")
    assert result.total_repair_count == 1 + int(mode == "combined")
    assert result.repair_budget.plan_repairs_used == 1
    assert result.repair_results[0].attempts == (2 if mode in {"interface", "semantic"} else 1)
    assert result.decision_history[0].action == RepairAction.REPAIR_PLAN
    assert len(result.failure_history) == len(result.decision_history)
    assert len(client.calls) == len(responses)

    requests = payloads(client)
    repair_index = len(initial) + len(first)
    context = requests[repair_index]["generation_failure"]["original_development_context"]
    assert context["development_plan"] == development_plan
    assert context["agent_specification"] == agent_spec
    assert requests[repair_index]["user_request"] == REQUEST
    review_index = repair_index + len(repair) - 1
    assert requests[review_index]["project_plan"] == candidate
    assert requests[review_index]["development_plan"] == development_plan
    assert requests[review_index]["agent_specification"]["name"] == agent_spec["name"]
    assert requests[review_index]["user_request"] == REQUEST
    assert all("target_file" in item for item in requests[review_index + 1 :])
    if mode == "interface":
        assert "interface_name_mismatch" in json.dumps(requests[repair_index + 1])
    elif mode == "semantic":
        assert "required behavior is incomplete" in json.dumps(requests[repair_index + 2])
    elif mode == "combined":
        assert result.decision_history[1].action == RepairAction.REPAIR_FILE
        assert result.recovered_files == ("main.py",)


@pytest.mark.parametrize("mode", ["unavailable", "semantic", "interface", "budget"])
def test_pipeline_repair_failure(project_plan, revised_plan, development_plan, agent_spec, mode):
    responses = [dump(project_plan), clean_review()] + failed_round(project_plan)
    options = {}
    if mode == "unavailable":
        responses += [dump(revised_plan), RuntimeError("Reviewer unavailable.")]
    elif mode == "semantic":
        responses += [dump(revised_plan), issue_review()] * 2
    elif mode == "interface":
        responses += [dump(invalid_interface_plan(revised_plan))] * 2
    else:
        options["max_total_repairs"] = 0
    client = FakeLLMClient(responses)
    with pytest.raises(AutonomousProjectGenerationError) as caught:
        run_pipeline(client, development_plan, agent_spec, **options)
    error = caught.value
    assert error.generation_rounds == 1
    assert error.repair_count == 0
    assert error.total_repair_count == int(mode != "budget")
    assert len(error.failure_history) == 1
    assert len(client.calls) == len(responses)
    if mode == "budget":
        assert error.last_decision.action == RepairAction.ABORT
        assert error.last_decision.decision.reason == RepairReason.TOTAL_BUDGET_EXHAUSTED
    else:
        assert error.last_decision.action == RepairAction.REPAIR_PLAN
        assert error.repair_budget.plan_repairs_used == 1
