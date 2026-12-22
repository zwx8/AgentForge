from copy import deepcopy

import pytest

from backend.app.agents.generator.adaptive_repair_policy import RepairAction
from backend.app.agents.generator.autonomous_project_generator import (
    AutonomousProjectGenerationError,
    AutonomousProjectGenerator,
)
from backend.app.agents.generator.project_dependency_graph import ProjectDependencyGraph
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_adaptive_repair_integration import (
    REQUEST,
    SOURCES,
    FakeLLMClient,
    make_round_responses,
    response,
)
from backend.tests.test_project_planning_service import agent_spec as agent_spec
from backend.tests.test_project_planning_service import development_plan as development_plan
from backend.tests.test_project_planning_service import model_project_plan as model_project_plan
from backend.tests.test_task_decomposition import proposal as proposal


@pytest.mark.parametrize("outcome", ["success", "invalid", "model_failure", "disabled", "budget"])
def test_decomposition(outcome, proposal, model_project_plan, development_plan, agent_spec):
    original = ProjectPlan.model_validate(model_project_plan)
    invalid = "def wrong(value):\n    return value\n"
    responses = make_round_responses(
        original,
        overrides={"custom_logic.py": [invalid, invalid]},
        stop_at="custom_logic.py",
    )
    candidate = deepcopy(proposal)
    if outcome == "invalid":
        candidate["revised_plan"]["description"] = "Changed project description."
    if outcome in ("success", "invalid"):
        responses.append(candidate)
    elif outcome == "model_failure":
        responses.append(RuntimeError("offline"))
    if outcome == "success":
        revised = ProjectPlan.model_validate(candidate["revised_plan"])
        sources = dict(SOURCES)
        sources["worker.py"] = "def transform(value):\n    return value.upper()\n"
        sources["custom_logic.py"] = (
            "from worker import transform\n\n"
            "def run(user_input: str) -> str:\n    return transform(user_input)\n"
        )
        responses.extend(
            response(path, sources[path])
            for path in ProjectDependencyGraph(revised).generation_order
        )
    client = FakeLLMClient(responses)
    generator = AutonomousProjectGenerator(
        client,
        enable_adaptive_repair=True,
        enable_task_decomposition=outcome != "disabled",
        max_task_decompositions=0 if outcome == "budget" else 1,
        max_file_repairs=0,
        max_plan_repairs=0,
        max_attempts_per_file=2,
        max_plan_repair_attempts=1,
    )
    kwargs = dict(
        request=REQUEST,
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=original,
    )
    if outcome == "success":
        result = generator.generate(**kwargs)
        assert result.is_complete
        assert result.generation_rounds == 2
        assert result.task_decomposition_count == 1
        assert result.repair_count == 0
        assert result.repair_budget.task_decompositions_used == 1
        assert "worker.py" in result.project.files
        assert result.decision_history[0].action == RepairAction.DECOMPOSE_TASK
    else:
        with pytest.raises(AutonomousProjectGenerationError) as caught:
            generator.generate(**kwargs)
        error = caught.value
        assert error.generation_rounds == 1
        assert error.final_plan == original
        assert error.task_decomposition_count == 0
        assert error.repair_budget.task_decompositions_used == int(
            outcome in ("invalid", "model_failure")
        )
    assert not client.responses
    assert original == ProjectPlan.model_validate(model_project_plan)
