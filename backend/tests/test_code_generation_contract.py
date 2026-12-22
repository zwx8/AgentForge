from __future__ import annotations

import json
from copy import deepcopy

import pytest

from backend.app.agents.generator.code_generation_context import (
    CodeGenerationContextBuilder,
)
from backend.app.agents.generator.code_generation_contract import (
    CODE_GENERATION_CONTRACT,
    build_generation_contract,
    build_interface_contract,
)
from backend.app.agents.generator.code_generation_prompt import (
    CODE_GENERATION_SYSTEM_PROMPT,
    build_code_generation_messages,
)
from backend.app.schemas.project_plan import ProjectPlan
from backend.tests.test_project_planning_service import (
    agent_spec as agent_spec,
)
from backend.tests.test_project_planning_service import (
    development_plan as development_plan,
)
from backend.tests.test_project_planning_service import (
    model_project_plan as model_project_plan,
)


@pytest.fixture
def context(
    agent_spec,
    development_plan,
    model_project_plan,
):
    builder = CodeGenerationContextBuilder(
        request="Build a custom standalone Agent.",
        development_plan=development_plan,
        agent_spec=agent_spec,
        project_plan=ProjectPlan.model_validate(model_project_plan),
    )

    return builder.build(
        "custom_logic.py",
        {},
    )


def test_required_interface_preserved(context):
    contracts = build_interface_contract(context)

    assert len(contracts) == 1

    assert contracts[0]["name"] == "run"

    assert contracts[0]["signature"] == ("run(user_input: str) -> str")


def test_module_scope_explicit(context):
    contract = build_interface_contract(context)[0]

    assert contract["scope"] == "module"

    assert contract["kind"] == "function"


@pytest.mark.parametrize(
    ("signature", "kind"),
    [
        (
            "run(user_input: str) -> str",
            "function",
        ),
        (
            "def run(user_input: str) -> str",
            "function",
        ),
        (
            "def run(user_input: str) -> str: ...",
            "function",
        ),
        (
            "async run(user_input: str) -> str",
            "async_function",
        ),
        (
            "async def run(user_input: str) -> str",
            "async_function",
        ),
        (
            "class CustomAgent:",
            "class",
        ),
    ],
)
def test_interface_kinds(
    context,
    signature,
    kind,
):
    context = deepcopy(context)

    context.target_file.interfaces[0].signature = signature

    contract = build_interface_contract(context)[0]

    assert contract["scope"] == "module"
    assert contract["kind"] == kind


def test_unsupported_signature_not_invented(
    context,
):
    context = deepcopy(context)

    context.target_file.interfaces[0].signature = "unsupported ???"

    contract = build_interface_contract(context)[0]

    assert contract["scope"] == "unspecified"
    assert contract["kind"] == "unspecified"


def test_empty_interfaces(context):
    context = deepcopy(context)

    context.target_file.interfaces.clear()

    assert build_interface_contract(context) == []


def test_generation_contract_target(context):
    contract = build_generation_contract(context)

    assert contract["target_path"] == ("custom_logic.py")

    assert contract["file_kind"] == "source"


def test_functionality_preservation(context):
    contract = build_generation_contract(context)

    assert contract["preserve_user_functionality"] is True

    assert contract["allow_fake_production_implementation"] is False

    assert contract["allow_silent_interface_changes"] is False


def test_dependencies_preserved(context):
    contract = build_generation_contract(context)

    assert contract["declared_external_dependencies"] == [
        dependency.model_dump(mode="json") for dependency in context.project_plan.dependencies
    ]

    assert contract["declared_local_dependencies"] == context.target_file.depends_on


def test_prompt_contains_contract(context):
    messages = build_code_generation_messages(context)

    payload = json.loads(messages[-1]["content"])

    assert payload["engineering_contract"] == (build_generation_contract(context))

    assert CODE_GENERATION_CONTRACT in (messages[0]["content"])


def test_original_request_preserved(context):
    messages = build_code_generation_messages(context)

    payload = json.loads(messages[-1]["content"])

    assert payload["user_request"] == (context.request)


def test_repair_contains_contract(context):
    messages = build_code_generation_messages(
        context,
        validation_feedback=("[MISSING_INTERFACE] Required public interface 'run' is missing."),
        previous_content=(
            "class CustomAgent:\n    def run(self, user_input):\n        return user_input\n"
        ),
    )

    payload = json.loads(messages[-1]["content"])

    assert "engineering_contract" in payload

    assert "MISSING_INTERFACE" in (payload["previous_validation_feedback"])

    assert "class CustomAgent" in (payload["previous_file_content"])


def test_contract_does_not_mutate_context(
    context,
):
    before = deepcopy(context.to_payload())

    build_generation_contract(context)

    assert context.to_payload() == before


def test_contract_returns_independent_data(
    context,
):
    contract = build_generation_contract(context)

    contract["required_public_interfaces"].clear()

    assert len(context.target_file.interfaces) == 1


@pytest.mark.parametrize(
    "builder",
    [
        build_generation_contract,
        build_interface_contract,
    ],
)
def test_invalid_context(builder):
    with pytest.raises(TypeError):
        builder(None)


def test_contract_forbids_scope_substitution():
    assert "A method inside a class is not a substitute" in CODE_GENERATION_CONTRACT


def test_contract_forbids_functionality_removal():
    assert "Do not remove required functionality" in CODE_GENERATION_CONTRACT


def test_contract_forbids_unresolved_import_names():
    assert "Do not remove an import while continuing" in CODE_GENERATION_CONTRACT


def test_contract_allows_test_doubles():
    assert "Mocks and test doubles may be used in test files" in CODE_GENERATION_CONTRACT


def test_codegen_prompt_requires_implementation_of_planned_target_agent_tools():
    assert 'status "planned" as a tool that must be implemented' in CODE_GENERATION_SYSTEM_PROMPT
    assert "absence from AgentForge's design-preset catalog" in CODE_GENERATION_SYSTEM_PROMPT
    assert "output_requirements" in CODE_GENERATION_SYSTEM_PROMPT
