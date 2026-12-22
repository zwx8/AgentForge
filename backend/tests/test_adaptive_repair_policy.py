from dataclasses import FrozenInstanceError

import pytest

from backend.app.agents.generator.adaptive_repair_policy import (
    AdaptiveRepairPolicy,
    RepairAction,
    RepairBudget,
    RepairCapabilities,
    RepairReason,
)
from backend.app.agents.generator.generation_failure import (
    GenerationFailureKind,
)
from backend.app.agents.generator.generation_failure_classifier import (
    FailureCategory,
    FailureClassification,
)

C = FailureCategory
A = RepairAction
R = RepairReason
K = GenerationFailureKind


@pytest.fixture
def policy():
    return AdaptiveRepairPolicy()


def classification(
    *categories,
    persistent=(),
    historical=None,
    kind=K.CONTENT_VALIDATION,
    failed_path="custom_logic.py",
):
    return FailureClassification(
        failed_path=failed_path,
        failure_kind=kind,
        current_categories=tuple(categories),
        historical_categories=(tuple(categories) if historical is None else tuple(historical)),
        persistent_categories=tuple(persistent),
        attempts=(),
    )


def test_default_budget():
    budget = RepairBudget()

    assert budget.remaining_file_repairs == 1
    assert budget.remaining_plan_repairs == 2
    assert budget.remaining_task_decompositions == 1
    assert budget.remaining_total_repairs == 4
    assert budget.total_repairs_used == 0
    assert not budget.exhausted


@pytest.mark.parametrize(
    "field",
    [
        "max_file_repairs",
        "max_plan_repairs",
        "max_task_decompositions",
        "max_total_repairs",
    ],
)
@pytest.mark.parametrize("value", [-1, 11])
def test_invalid_budget_limit(field, value):
    with pytest.raises(ValueError):
        RepairBudget(**{field: value})


@pytest.mark.parametrize(
    "value",
    [True, 1.5, "2", None],
)
def test_invalid_budget_type(value):
    with pytest.raises(TypeError):
        RepairBudget(max_file_repairs=value)


def test_negative_usage():
    with pytest.raises(ValueError):
        RepairBudget(file_repairs_used=-1)


def test_usage_exceeds_limit():
    with pytest.raises(ValueError):
        RepairBudget(file_repairs_used=2)


def test_usage_exceeds_total_limit():
    with pytest.raises(ValueError):
        RepairBudget(
            max_total_repairs=1,
            file_repairs_used=1,
            plan_repairs_used=1,
        )


def test_invalid_usage_type():
    with pytest.raises(TypeError):
        RepairBudget(file_repairs_used=True)


def test_consume_file_budget():
    budget = RepairBudget()

    updated = budget.consume(A.REPAIR_FILE)

    assert updated.file_repairs_used == 1
    assert updated.remaining_file_repairs == 0
    assert updated.remaining_total_repairs == 3

    assert budget.file_repairs_used == 0


def test_consume_plan_budget():
    budget = RepairBudget().consume(A.REPAIR_PLAN)

    assert budget.plan_repairs_used == 1
    assert budget.remaining_plan_repairs == 1


def test_consume_decomposition_budget():
    budget = RepairBudget().consume(A.DECOMPOSE_TASK)

    assert budget.task_decompositions_used == 1
    assert budget.remaining_task_decompositions == 0


def test_consume_exhausted_action():
    budget = RepairBudget().consume(A.REPAIR_FILE)

    with pytest.raises(ValueError):
        budget.consume(A.REPAIR_FILE)


def test_abort_cannot_consume_budget():
    with pytest.raises(ValueError):
        RepairBudget().consume(A.ABORT)


def test_invalid_action_type():
    with pytest.raises(TypeError):
        RepairBudget().can_consume("repair_file")


def test_total_budget_limits_individual_actions():
    budget = RepairBudget(max_total_repairs=1).consume(A.REPAIR_PLAN)

    assert budget.exhausted
    assert budget.remaining_file_repairs == 0
    assert budget.remaining_plan_repairs == 0
    assert budget.remaining_task_decompositions == 0


def test_budget_is_immutable():
    budget = RepairBudget()

    with pytest.raises(FrozenInstanceError):
        budget.file_repairs_used = 1


def test_budget_payload():
    payload = RepairBudget().to_payload()

    assert payload["total_repairs_used"] == 0
    assert payload["remaining_total_repairs"] == 4


def test_default_capabilities():
    capabilities = RepairCapabilities()

    assert capabilities.supports(A.REPAIR_FILE)
    assert capabilities.supports(A.REPAIR_PLAN)
    assert not capabilities.supports(A.DECOMPOSE_TASK)
    assert capabilities.supports(A.ABORT)


def test_invalid_capabilities():
    with pytest.raises(TypeError):
        RepairCapabilities(file_repair=1)


def test_invalid_capability_action():
    with pytest.raises(TypeError):
        RepairCapabilities().supports("repair_file")


@pytest.mark.parametrize(
    "category",
    [
        C.SYNTAX,
        C.NAME_RESOLUTION,
        C.INTERFACE,
        C.IMPLEMENTATION,
    ],
)
def test_file_repair_categories(policy, category):
    decision = policy.decide(
        classification(category),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_FILE
    assert not decision.should_abort
    assert not decision.requires_plan_change


def test_dependency_review(policy):
    decision = policy.decide(
        classification(C.DEPENDENCY),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_PLAN

    assert decision.reason == R.DEPENDENCY_REVIEW_REQUIRED


def test_module_relationship_review(policy):
    decision = policy.decide(
        classification(C.MODULE_RELATIONSHIP),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_PLAN

    assert decision.reason == R.MODULE_RELATIONSHIP_REVIEW_REQUIRED


def test_output_contract_repair(policy):
    decision = policy.decide(
        classification(
            C.OUTPUT_CONTRACT,
            kind=K.INVALID_RESPONSE,
        ),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_FILE

    assert decision.reason == R.OUTPUT_CONTRACT_FAILURE


@pytest.mark.parametrize(
    ("category", "kind", "reason"),
    [
        (
            C.INFRASTRUCTURE,
            K.MODEL_REQUEST,
            R.INFRASTRUCTURE_FAILURE,
        ),
        (
            C.ANALYSIS_FAILURE,
            K.CONTENT_VALIDATION,
            R.STATIC_ANALYSIS_FAILURE,
        ),
        (
            C.CONTEXT,
            K.CONTEXT_BUILD,
            R.CONTEXT_FAILURE,
        ),
        (
            C.PROJECT_INTEGRITY,
            K.PROJECT_INTEGRITY,
            R.PROJECT_INTEGRITY_FAILURE,
        ),
        (
            C.UNKNOWN,
            K.UNKNOWN,
            R.UNKNOWN_FAILURE,
        ),
    ],
)
def test_terminal_failures(
    policy,
    category,
    kind,
    reason,
):
    decision = policy.decide(
        classification(category, kind=kind),
        RepairBudget(),
    )

    assert decision.should_abort
    assert decision.reason == reason


def test_infrastructure_kind_is_authoritative(policy):
    decision = policy.decide(
        classification(
            C.DEPENDENCY,
            kind=K.MODEL_REQUEST,
        ),
        RepairBudget(),
    )

    assert decision.should_abort
    assert decision.reason == R.INFRASTRUCTURE_FAILURE


def test_analysis_failure_overrides_dependency(policy):
    decision = policy.decide(
        classification(
            C.DEPENDENCY,
            C.ANALYSIS_FAILURE,
        ),
        RepairBudget(),
    )

    assert decision.should_abort
    assert decision.reason == R.STATIC_ANALYSIS_FAILURE


def test_unknown_mixed_failure_is_conservative(policy):
    decision = policy.decide(
        classification(C.DEPENDENCY, C.UNKNOWN),
        RepairBudget(),
    )

    assert decision.should_abort
    assert decision.reason == R.UNKNOWN_FAILURE


def test_empty_categories(policy):
    decision = policy.decide(
        classification(),
        RepairBudget(),
    )

    assert decision.should_abort


def test_missing_failed_path(policy):
    decision = policy.decide(
        classification(
            C.SYNTAX,
            failed_path=None,
        ),
        RepairBudget(),
    )

    assert decision.should_abort


def test_syntax_has_priority_over_dependency(policy):
    decision = policy.decide(
        classification(C.DEPENDENCY, C.SYNTAX),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_FILE


def test_historical_dependency_does_not_trigger_plan(
    policy,
):
    decision = policy.decide(
        classification(
            C.NAME_RESOLUTION,
            historical=(
                C.DEPENDENCY,
                C.NAME_RESOLUTION,
            ),
        ),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_FILE


def test_historical_interface_does_not_trigger_plan(
    policy,
):
    decision = policy.decide(
        classification(
            C.SYNTAX,
            historical=(C.INTERFACE, C.SYNTAX),
            persistent=(C.SYNTAX,),
        ),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_FILE


def test_persistent_interface_prefers_file_repair(
    policy,
):
    decision = policy.decide(
        classification(
            C.INTERFACE,
            persistent=(C.INTERFACE,),
        ),
        RepairBudget(),
        capabilities=RepairCapabilities(task_decomposition=True),
    )

    assert decision.action == A.REPAIR_FILE


def test_persistent_interface_can_decompose(policy):
    decision = policy.decide(
        classification(
            C.INTERFACE,
            persistent=(C.INTERFACE,),
        ),
        RepairBudget(file_repairs_used=1),
        capabilities=RepairCapabilities(task_decomposition=True),
    )

    assert decision.action == A.DECOMPOSE_TASK

    assert decision.reason == R.PERSISTENT_IMPLEMENTATION_FAILURE


def test_persistent_implementation_can_decompose(
    policy,
):
    decision = policy.decide(
        classification(
            C.IMPLEMENTATION,
            persistent=(C.IMPLEMENTATION,),
        ),
        RepairBudget(file_repairs_used=1),
        capabilities=RepairCapabilities(task_decomposition=True),
    )

    assert decision.action == A.DECOMPOSE_TASK


def test_nonpersistent_interface_does_not_decompose(
    policy,
):
    decision = policy.decide(
        classification(C.INTERFACE),
        RepairBudget(file_repairs_used=1),
        capabilities=RepairCapabilities(task_decomposition=True),
    )

    assert decision.should_abort
    assert decision.reason == R.ACTION_BUDGET_EXHAUSTED


def test_unavailable_decomposition(policy):
    decision = policy.decide(
        classification(
            C.INTERFACE,
            persistent=(C.INTERFACE,),
        ),
        RepairBudget(file_repairs_used=1),
    )

    assert decision.should_abort
    assert decision.reason == R.ACTION_UNAVAILABLE


def test_exhausted_decomposition_budget(policy):
    decision = policy.decide(
        classification(
            C.INTERFACE,
            persistent=(C.INTERFACE,),
        ),
        RepairBudget(
            file_repairs_used=1,
            task_decompositions_used=1,
        ),
        capabilities=RepairCapabilities(task_decomposition=True),
    )

    assert decision.should_abort
    assert decision.reason == R.ACTION_BUDGET_EXHAUSTED


def test_exhausted_syntax_repair_never_replans(policy):
    decision = policy.decide(
        classification(
            C.SYNTAX,
            persistent=(C.SYNTAX,),
        ),
        RepairBudget(file_repairs_used=1),
        capabilities=RepairCapabilities(task_decomposition=True),
    )

    assert decision.should_abort
    assert not decision.requires_plan_change


def test_exhausted_name_repair_never_replans(policy):
    decision = policy.decide(
        classification(C.NAME_RESOLUTION),
        RepairBudget(file_repairs_used=1),
    )

    assert decision.should_abort
    assert not decision.requires_plan_change


def test_exhausted_plan_budget(policy):
    decision = policy.decide(
        classification(C.DEPENDENCY),
        RepairBudget(plan_repairs_used=2),
    )

    assert decision.should_abort
    assert decision.reason == R.ACTION_BUDGET_EXHAUSTED


def test_total_budget_exhausted(policy):
    decision = policy.decide(
        classification(C.SYNTAX),
        RepairBudget(max_total_repairs=0),
    )

    assert decision.should_abort
    assert decision.reason == R.TOTAL_BUDGET_EXHAUSTED


def test_unavailable_file_repair(policy):
    decision = policy.decide(
        classification(C.SYNTAX),
        RepairBudget(),
        capabilities=RepairCapabilities(file_repair=False),
    )

    assert decision.should_abort
    assert decision.reason == R.ACTION_UNAVAILABLE


def test_unavailable_plan_repair(policy):
    decision = policy.decide(
        classification(C.DEPENDENCY),
        RepairBudget(),
        capabilities=RepairCapabilities(plan_repair=False),
    )

    assert decision.should_abort
    assert decision.reason == R.ACTION_UNAVAILABLE


def test_live_round_one(policy):
    decision = policy.decide(
        classification(
            C.INTERFACE,
            C.DEPENDENCY,
            persistent=(C.INTERFACE,),
        ),
        RepairBudget(),
    )

    assert decision.action == A.REPAIR_PLAN
    assert decision.requires_plan_change


def test_live_round_two(policy):
    budget = RepairBudget(plan_repairs_used=1)

    decision = policy.decide(
        classification(
            C.SYNTAX,
            historical=(C.INTERFACE, C.SYNTAX),
            persistent=(C.SYNTAX,),
        ),
        budget,
    )

    assert decision.action == A.REPAIR_FILE
    assert not decision.requires_plan_change


def test_decision_does_not_consume_budget(policy):
    budget = RepairBudget()

    decision = policy.decide(
        classification(C.SYNTAX),
        budget,
    )

    assert decision.budget.total_repairs_used == 0
    assert budget.total_repairs_used == 0


def test_decision_consumes_budget_explicitly(policy):
    decision = policy.decide(
        classification(C.SYNTAX),
        RepairBudget(),
    )

    updated = decision.consume_budget()

    assert updated.file_repairs_used == 1
    assert decision.budget.file_repairs_used == 0


def test_abort_does_not_consume_budget(policy):
    budget = RepairBudget()

    decision = policy.decide(
        classification(C.UNKNOWN),
        budget,
    )

    assert decision.consume_budget() == budget


def test_decision_payload(policy):
    decision = policy.decide(
        classification(C.DEPENDENCY),
        RepairBudget(),
    )

    payload = decision.to_payload()

    assert payload["action"] == "repair_plan"
    assert payload["categories"] == ["dependency"]
    assert payload["requires_plan_change"] is True
    assert payload["should_abort"] is False
    assert payload["failed_path"] == "custom_logic.py"


def test_decision_is_immutable(policy):
    decision = policy.decide(
        classification(C.SYNTAX),
        RepairBudget(),
    )

    with pytest.raises(FrozenInstanceError):
        decision.action = A.ABORT


def test_invalid_classification(policy):
    with pytest.raises(TypeError):
        policy.decide({}, RepairBudget())


def test_invalid_budget(policy):
    with pytest.raises(TypeError):
        policy.decide(
            classification(C.SYNTAX),
            {},
        )


def test_invalid_capabilities_argument(policy):
    with pytest.raises(TypeError):
        policy.decide(
            classification(C.SYNTAX),
            RepairBudget(),
            capabilities={},
        )


def test_budget_shared_across_actions(policy):
    budget = RepairBudget(max_total_repairs=2)

    first = policy.decide(
        classification(C.DEPENDENCY),
        budget,
    )

    budget = first.consume_budget()

    second = policy.decide(
        classification(C.SYNTAX),
        budget,
    )

    budget = second.consume_budget()

    third = policy.decide(
        classification(C.DEPENDENCY),
        budget,
    )

    assert first.action == A.REPAIR_PLAN
    assert second.action == A.REPAIR_FILE
    assert third.should_abort

    assert third.reason == R.TOTAL_BUDGET_EXHAUSTED

    assert budget.total_repairs_used == 2
