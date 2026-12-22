# -*- coding: utf-8 -*-
"""Deterministic acceptance design contracts (KB-QA showcase)."""
from __future__ import annotations

import json

from backend.app.agents.generator.acceptance_plan_reviewer import review_matches
from backend.app.agents.generator.acceptance_planning_service import heal_acceptance_plan
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.agents.generator.project_plan_normalizer import ProjectPlanNormalizer
from backend.app.schemas.acceptance_design_contract import (
    LOCAL_KB_QA_ACCEPTANCE_TEMPLATES,
    acceptance_design_contract_issues,
    apply_kb_qa_criterion_templates,
    design_contract_satisfied,
    is_local_kb_qa_request,
    synthesize_design_contract_pass_review,
)
from backend.app.schemas.acceptance_plan import (
    AcceptanceDraft,
    AcceptancePlan,
    acceptance_feasibility_issues,
)
from backend.app.schemas.project_plan import ProjectPlan


SHOWCASE_REQUEST = (
    "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
    "命令行入口；自动化测试；回答需尽量带来源提示；无法回答时明确拒答。"
)


def _project(criteria: list[str] | None = None) -> ProjectPlan:
    return ProjectPlan.model_validate(
        {
            "project_name": "local_knowledge_qa_agent",
            "description": "KB QA CLI",
            "architecture_summary": "Pure Python CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["load/ask/interactive"],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": criteria
            or list(LOCAL_KB_QA_ACCEPTANCE_TEMPLATES),
        }
    )


def _plan_from_draft(draft: dict, *, request: str, project: ProjectPlan) -> AcceptancePlan:
    return AcceptancePlan(
        project_name=project.project_name,
        entrypoint=project.entrypoint,
        request_digest=fingerprint(request),
        project_plan_digest=fingerprint(project.model_dump(mode="json")),
        criteria=tuple(project.acceptance_criteria),
        draft=AcceptanceDraft.model_validate_json(json.dumps(draft, ensure_ascii=False)),
    )


def test_is_local_kb_qa_request_matches_showcase_brief():
    assert is_local_kb_qa_request(SHOWCASE_REQUEST)
    assert not is_local_kb_qa_request("写一个纯计算器 CLI")


def test_project_plan_normalizer_pins_kb_qa_templates():
    response = {
        "acceptance_criteria": [
            "Running python src/main.py load <directory> prints index_status succeeded.",
            "ask must cite [source_path] absolute paths.",
            "ask unrelated exits 1 with cannot answer.",
            "interactive then exit.",
            "no args prints unrecognized.",
        ]
    }
    result = ProjectPlanNormalizer.normalize(response, request=SHOWCASE_REQUEST)
    assert result["acceptance_criteria"] == list(LOCAL_KB_QA_ACCEPTANCE_TEMPLATES)
    assert apply_kb_qa_criterion_templates(
        response["acceptance_criteria"], request=SHOWCASE_REQUEST
    ) == list(LOCAL_KB_QA_ACCEPTANCE_TEMPLATES)


def test_heal_and_deterministic_gate_fix_0d082_style_draft():
    """0d082: duplicate empty argv, unrecognized stderr, bare citation, json=1."""
    project = _project()
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "docs/sample.txt",
                "content": "Local knowledge base agent loads documents.\n",
            },
            {
                "path": "docs/notes.md",
                "content": "# Notes\nPython CLI with citations.\n",
            },
        ],
        "cases": [
            {
                "case_id": "startup_no_args",
                "title": "No args",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "unrecognized",
                                "basis": "wrong for missing subcommand",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_directory_success",
                "title": "Load docs",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/docs/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "/index_status",
                                "expected": '"success"',
                                "basis": "index ok",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_with_citation",
                "title": "Ask cites source",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/docs/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "index_status: success",
                                "basis": "load",
                            },
                        ],
                    },
                    {
                        "argv": ["ask", "What is in the document?"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "notes.md",
                                "basis": "bare leaf without brackets",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "ask_refusal_unrelated",
                "title": "Refuse",
                "kind": "negative",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ask", "completely unrelated nonsense xyz"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法回答",
                                "basis": "refusal",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "interactive_session",
                "title": "Interactive",
                "kind": "behavior",
                "criterion_indices": [4],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/docs/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": "1",
                                "basis": "broken root equals",
                            },
                        ],
                    },
                    {
                        "argv": ["interactive"],
                        "stdin": "What is AI?\nexit\n",
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "AI",
                                "basis": "answer",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "no_args_usage_error",
                "title": "No subcommand",
                "kind": "behavior",
                "criterion_indices": [5],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "unrecognized",
                                "basis": "wrong tip",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=SHOWCASE_REQUEST, project=project)
    pre = acceptance_design_contract_issues(plan, request=SHOWCASE_REQUEST)
    assert any("Duplicate empty-argv" in item for item in pre)
    assert any("unrecognized" in item for item in pre)

    healed = heal_acceptance_plan(plan, request=SHOWCASE_REQUEST)
    by_id = {case.case_id: case for case in healed.draft.cases}

    startup = by_id["startup_no_args"]
    assert list(startup.steps[0].argv) == ["--help"]
    assert startup.steps[0].assertions[0].expected == "0"

    no_args = by_id["no_args_usage_error"]
    assert list(no_args.steps[0].argv) == []
    assert no_args.steps[0].assertions[1].expected == "usage"

    cite = by_id["ask_with_citation"].steps[1].assertions[1].expected
    assert cite.startswith("[") and "notes.md" in cite

    load_text = by_id["interactive_session"].steps[0].assertions[1]
    assert load_text.kind == "stdout_contains"
    assert load_text.expected == "index_status: success"

    load_dir = by_id["load_directory_success"].steps[0].assertions
    assert any(
        item.kind == "stdout_contains" and item.expected == "index_status: success"
        for item in load_dir
    )
    assert all(item.kind != "json_equals" for item in load_dir)

    assert design_contract_satisfied(healed, request=SHOWCASE_REQUEST)
    assert acceptance_feasibility_issues(healed, request=SHOWCASE_REQUEST) == []

    synthetic = synthesize_design_contract_pass_review(healed)
    assert review_matches(synthetic, healed)


def test_startup_titled_no_args_still_becomes_help_not_empty():
    """aa2bb3: allows_empty markers on startup must not keep argv=[]."""
    project = _project(criteria=[LOCAL_KB_QA_ACCEPTANCE_TEMPLATES[4]])
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "docs/sample.txt",
                "content": "Local knowledge base agent loads documents.\n",
            }
        ],
        "cases": [
            {
                "case_id": "startup_no_args",
                "title": "No args / empty argv smoke",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "no_args_usage_error",
                "title": "No subcommand",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=SHOWCASE_REQUEST, project=project)
    healed = heal_acceptance_plan(plan, request=SHOWCASE_REQUEST)
    startup = next(c for c in healed.draft.cases if c.case_id == "startup_no_args")
    assert list(startup.steps[0].argv) == ["--help"]
    no_args = next(c for c in healed.draft.cases if c.case_id == "no_args_usage_error")
    assert list(no_args.steps[0].argv) == []
    assert acceptance_feasibility_issues(healed, request=SHOWCASE_REQUEST) == []


def test_kb_qa_startup_empty_argv_heals_without_behavior_pair():
    """aa2bb3: batch-1 startup empty argv before no_args case exists → --help."""
    project = _project(criteria=[LOCAL_KB_QA_ACCEPTANCE_TEMPLATES[0]])
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "docs/sample.txt",
                "content": "Local knowledge base agent loads documents.\n",
            }
        ],
        "cases": [
            {
                "case_id": "startup_smoke",
                "title": "Startup",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_ok",
                "title": "Load",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/docs/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "success",
                                "basis": "index",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=SHOWCASE_REQUEST, project=project)
    healed = heal_acceptance_plan(plan, request=SHOWCASE_REQUEST)
    startup = next(c for c in healed.draft.cases if c.case_id == "startup_smoke")
    assert list(startup.steps[0].argv) == ["--help"]


def test_merged_batches_duplicate_empty_argv_healed_before_feasibility():
    """aa2bb3: startup (batch1) + no_args (batch2) reunited → heal then feasible."""
    project = _project(criteria=[LOCAL_KB_QA_ACCEPTANCE_TEMPLATES[4]])
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "docs/sample.txt",
                "content": "Local knowledge base agent loads documents.\n",
            }
        ],
        "cases": [
            {
                "case_id": "startup_no_args",
                "title": "No args",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "no_args_usage_error",
                "title": "No subcommand",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=SHOWCASE_REQUEST, project=project)
    assert any(
        "Duplicate empty-argv" in item
        for item in acceptance_design_contract_issues(plan, request=SHOWCASE_REQUEST)
    )
    healed = heal_acceptance_plan(plan, request=SHOWCASE_REQUEST)
    assert list(healed.draft.cases[0].steps[0].argv) == ["--help"]
    assert list(healed.draft.cases[1].steps[0].argv) == []
    assert healed.draft.cases[1].steps[0].assertions[0].expected == "[1, 2]"
    assert acceptance_feasibility_issues(healed, request=SHOWCASE_REQUEST) == []


def test_heal_kb_qa_moves_ask_oracles_off_load_steps_9a88():
    """9a88: citation/refusal/Interactive on load + bare 'indexing' must be healed."""
    project = _project()
    draft = {
        "launch": "script",
        "fixtures": [
            {
                "path": "docs/doc1.txt",
                "content": "Python supports procedural and object-oriented styles.\n",
            },
            {
                "path": "docs/doc2.txt",
                "content": "Local knowledge base fixture document two.\n",
            },
        ],
        "cases": [
            {
                "case_id": "startup_no_args",
                "title": "Help smoke",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "help"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_documents_success",
                "title": "Load fixture documents",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "--path", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "indexing",
                                "basis": "weak wording",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_with_citation",
                "title": "Ask with citation",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["load", "--path", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "[来源: doc1.txt]",
                                "basis": "misplaced on load",
                            },
                        ],
                    },
                    {
                        "argv": ["ask", "--question", "Python支持哪些编程方式？"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "[来源: doc1.txt]",
                                "basis": "citation",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "ask_refusal_unrelated",
                "title": "Refuse unrelated",
                "kind": "negative",
                "criterion_indices": [3],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["load", "--path", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法回答",
                                "basis": "misplaced refusal on load",
                            },
                        ],
                    },
                    {
                        "argv": ["ask", "--question", "量子计算的原理是什么？"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法回答",
                                "basis": "refusal",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "interactive_mode_exit",
                "title": "Interactive",
                "kind": "behavior",
                "criterion_indices": [4],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["load", "--path", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "Interactive",
                                "basis": "misplaced",
                            },
                        ],
                    },
                    {
                        "argv": ["interactive"],
                        "stdin": "Python支持哪些编程方式？\nexit\n",
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "[来源: doc1.txt]",
                                "basis": "citation",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "no_args_usage_error",
                "title": "No args",
                "kind": "behavior",
                "criterion_indices": [5],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=SHOWCASE_REQUEST, project=project)
    dirty = acceptance_design_contract_issues(plan, request=SHOWCASE_REQUEST)
    assert any("ask-semantic" in item or "too weak" in item for item in dirty)

    healed = heal_acceptance_plan(plan, request=SHOWCASE_REQUEST)
    by_id = {case.case_id: case for case in healed.draft.cases}

    load_expected = [
        item.expected
        for item in by_id["load_documents_success"].steps[0].assertions
        if item.kind == "stdout_contains"
    ]
    assert "index_status: success" in load_expected
    assert "indexing" not in load_expected

    ask_load = by_id["ask_with_citation"].steps[0]
    assert all(
        not (item.kind == "stdout_contains" and "来源" in (item.expected or ""))
        for item in ask_load.assertions
    )
    assert any(
        item.kind == "stdout_contains" and "index_status: success" in (item.expected or "")
        for item in ask_load.assertions
    )
    ask_ask = by_id["ask_with_citation"].steps[1]
    assert any(
        item.kind == "stdout_contains" and "来源" in (item.expected or "")
        for item in ask_ask.assertions
    )

    refusal_load = by_id["ask_refusal_unrelated"].steps[0]
    assert all(
        "无法回答" not in (item.expected or "")
        for item in refusal_load.assertions
        if item.kind == "stdout_contains"
    )

    interactive_load = by_id["interactive_mode_exit"].steps[0]
    assert all(
        "interactive" not in (item.expected or "").casefold()
        for item in interactive_load.assertions
        if item.kind == "stdout_contains"
    )
    # Bare "Interactive" must be dropped — not relocated onto the interactive step.
    interactive_ask = by_id["interactive_mode_exit"].steps[1]
    assert all(
        (item.expected or "").strip().casefold() != "interactive"
        for item in interactive_ask.assertions
        if item.kind == "stdout_contains"
    )
    assert any(
        item.kind == "stdout_contains" and "来源" in (item.expected or "")
        for item in interactive_ask.assertions
    )

    assert by_id["no_args_usage_error"].steps[0].assertions[0].expected == "[1, 2]"
    assert design_contract_satisfied(healed, request=SHOWCASE_REQUEST)
    assert acceptance_feasibility_issues(healed, request=SHOWCASE_REQUEST) == []


def test_normalize_kb_qa_pins_load_json_equals_to_stdout_at_source_888a():
    """Source fix: normalize (not only design heal) rewrites load json_equals."""
    from backend.app.agents.generator.acceptance_planning_service import (
        _normalize_acceptance_payload,
    )

    raw = {
        "launch": "script",
        "fixtures": [{"path": "docs/a.txt", "content": "alpha\n"}],
        "cases": [
            {
                "case_id": "load_docs",
                "title": "Load",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/docs/a.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "/index_status",
                                "expected": '"success"',
                                "basis": "LLM invented JSON proof",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    fixed = _normalize_acceptance_payload(raw, request=SHOWCASE_REQUEST)
    assertions = fixed["cases"][0]["steps"][0]["assertions"]
    assert all(item.get("kind") != "json_equals" for item in assertions)
    assert any(
        item.get("kind") == "stdout_contains"
        and item.get("expected") == "index_status: success"
        for item in assertions
    )


def test_heal_kb_qa_json_equals_index_status_to_stdout_888a():
    """888a5a8: text CLI load — json_equals /index_status → stdout_contains."""
    project = _project(criteria=[LOCAL_KB_QA_ACCEPTANCE_TEMPLATES[0]])
    draft = {
        "launch": "script",
        "fixtures": [
            {
                "path": "docs/sample.txt",
                "content": "Local knowledge base fixture about Python CLI.\n",
            }
        ],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "help"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_json_status",
                "title": "Load docs",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/docs/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "/index_status",
                                "expected": '"success"',
                                "basis": "false JSON proof on text CLI",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_root_success_word",
                "title": "Load root success",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "--path", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": '"success"',
                                "basis": "broken root",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=SHOWCASE_REQUEST, project=project)
    dirty = acceptance_design_contract_issues(plan, request=SHOWCASE_REQUEST)
    assert any("stdout_contains" in item and "json_equals" in item for item in dirty)

    healed = heal_acceptance_plan(plan, request=SHOWCASE_REQUEST)
    by_id = {case.case_id: case for case in healed.draft.cases}
    for case_id in ("load_json_status", "load_root_success_word"):
        assertions = by_id[case_id].steps[0].assertions
        assert all(item.kind != "json_equals" for item in assertions)
        assert any(
            item.kind == "stdout_contains"
            and item.expected == "index_status: success"
            for item in assertions
        )
    assert design_contract_satisfied(healed, request=SHOWCASE_REQUEST)
    assert acceptance_feasibility_issues(healed, request=SHOWCASE_REQUEST) == []
