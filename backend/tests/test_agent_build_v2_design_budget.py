from unittest.mock import Mock

import pytest

from backend.app.agents.architect.service import ArchitectService
from backend.app.agents.planner.service import PlannerService
from backend.app.services import agent_build_v2_service as module


class StopModel(RuntimeError):
    pass


@pytest.mark.parametrize("budget", [1800, 8192])
def test_planner_budget(budget):
    client = Mock()
    client.chat_json.side_effect = StopModel
    service = (
        PlannerService(client)
        if budget == 1800
        else PlannerService(client, max_output_tokens=budget)
    )
    with pytest.raises(StopModel):
        service.create_plan("Create a local knowledge base agent.")
    assert client.chat_json.call_args.kwargs["max_tokens"] == budget


@pytest.mark.parametrize("v2", [False, True])
def test_architect_budget(v2):
    client = Mock()
    client.chat_json.side_effect = StopModel
    plan = Mock()
    plan.model_dump.return_value = {}
    service = ArchitectService(module._ArchitectBudgetClient(client) if v2 else client, Mock())
    with pytest.raises(StopModel):
        service._create_decision(plan)
    assert client.chat_json.call_args.kwargs["max_tokens"] == (4096 if v2 else 900)


def test_v2_actual_graph_planner_failure_report(monkeypatch):
    client = Mock()
    client.chat_json.side_effect = StopModel
    monkeypatch.setattr(module, "check_sandbox_ready", lambda: {"passed": True})
    monkeypatch.setattr(module, "create_llm_client", lambda: client)
    service = module.AgentBuildV2Service()
    try:
        key = service.submit("Create a local knowledge base agent.")["build_id"]
    finally:
        service.close()
    assert client.chat_json.call_args.kwargs["max_tokens"] == 8192
    assert service.status(key)["status"] == "failed"
    assert service.report(key)["failure"]["stage"] == "design"
    assert service.download(key) is None


def test_v2_preflight_failure_prevents_model_calls(monkeypatch, tmp_path):
    from backend.app.sandbox.executor import SandboxExecutionError

    check = Mock(side_effect=SandboxExecutionError("Docker unavailable"))
    client_factory = Mock()
    monkeypatch.setattr(module, "check_sandbox_ready", check)
    monkeypatch.setattr(module, "create_llm_client", client_factory)
    service = module.AgentBuildV2Service(checkpoint_dir=tmp_path)
    try:
        key = service.submit("Create a local agent.")["build_id"]
    finally:
        service.close()
    client_factory.assert_not_called()
    assert service.status(key)["stage"] == "preflight"
    assert service.status(key)["status"] == "failed"
    assert service.report(key)["preflight"]["passed"] is False
    assert service._checkpoint_store.load(key)["last_failure"]["stage"] == "preflight"


def test_v2_wires_existing_planner_semantic_review(monkeypatch, tmp_path):
    client = Mock()
    graph = Mock(side_effect=StopModel)
    monkeypatch.setattr(module, "check_sandbox_ready", lambda: {"passed": True})
    monkeypatch.setattr(module, "create_llm_client", lambda: client)
    monkeypatch.setattr(module, "configure_router", lambda c: c)
    monkeypatch.setattr(module, "build_agent_graph", graph)
    service = module.AgentBuildV2Service(checkpoint_dir=tmp_path)
    try:
        key = service.submit("Create a local knowledge base agent.")["build_id"]
    finally:
        service.close()
    graph.assert_called_once()
    planner = graph.call_args.kwargs["planner_service"]
    assert isinstance(planner, PlannerService)
    assert planner._semantic_reviewer is not None
    assert service.status(key)["status"] == "failed"
    assert service.download(key) is None
    client.chat_json.assert_not_called()
