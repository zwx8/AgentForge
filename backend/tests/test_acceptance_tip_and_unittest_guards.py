# -*- coding: utf-8 -*-
"""Guards: brittle tip oracles and unittest/pytest acceptance cases."""
from __future__ import annotations

import json

from backend.app.agents.generator.acceptance_plan_reviewer import (
    AcceptanceReviewResponse,
    CaseReview,
    CriterionReview,
    reconcile_platform_mockability,
)
from backend.app.agents.generator.acceptance_planning_service import heal_acceptance_plan
from backend.app.agents.generator.checkpoint import fingerprint
from backend.app.schemas.acceptance_plan import (
    AcceptanceDraft,
    AcceptancePlan,
    _is_generic_tip_contains_expected,
    _is_unit_test_runner_argv,
    _preferred_failure_tip_from_text,
    acceptance_case_feasibility_issues,
    acceptance_feasibility_issues,
    suggest_contains_expected,
)
from backend.app.schemas.project_plan import ProjectPlan


def _project() -> ProjectPlan:
    return ProjectPlan.model_validate(
        {
            "project_name": "meeting_agent",
            "description": "Meeting minutes organizer",
            "architecture_summary": "Pure Python CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Import, extract, remind."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Import a sample minutes file.",
                "pytest 全部通过。",
            ],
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


def test_generic_tip_words_detected_and_preferred_phrase():
    assert _is_generic_tip_contains_expected("错误")
    assert _is_generic_tip_contains_expected("失败")
    assert _is_generic_tip_contains_expected("error")
    assert not _is_generic_tip_contains_expected("无法连接")
    tip = _preferred_failure_tip_from_text(
        "输出清楚中文提示，如包含'错误'或'失败'或'无法连接'"
    )
    assert tip == "无法连接"


def test_unit_test_runner_argv_detection():
    assert _is_unit_test_runner_argv(["-m", "unittest", "discover", "tests"])
    assert _is_unit_test_runner_argv(["pytest", "tests/"])
    assert _is_unit_test_runner_argv(["-m", "pytest", "-q"])
    assert not _is_unit_test_runner_argv(["remind", "--owner", "张三"])


def test_suggest_contains_prefers_meeting_id_and_directory_over_junk():
    from backend.app.schemas.acceptance_plan import suggest_contains_expected

    meeting = suggest_contains_expected(
        case_id="import_valid_file",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["import", "{fixtures}/samples/MTG-2024-001.md"],
        title="Import prints complete meeting id",
        basis="标准输出包含完整会议编号 MTG-2024-001；导入 2 条记录",
        fixtures=[
            {
                "path": "samples/MTG-2024-001.md",
                "content": "会议编号：MTG-2024-001\n待办：写手册\n",
            }
        ],
        expected="2",
    )
    assert meeting == "MTG-2024-001"

    directory = suggest_contains_expected(
        case_id="import_directory_error",
        case_kind="negative",
        assertion_kind="stdout_contains",
        argv=["import", "samples/"],
        title="Import directory shows Chinese prompt",
        basis="路径是目录而非文件，应提示目录；用户也要求不自动发送邮件",
        fixtures=[],
        expected="success",
    )
    assert "目录" in directory
    assert directory != "email"
    assert directory != "success"


def test_heal_rewrites_missing_file_tip_away_from_connectivity_phrase():
    """Regression from 4a73: FileNotFound cases must not assert 无法连接."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Load docs."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Load a document and print a chunk count.",
                (
                    "The CLI exits non-zero and prints a file-not-found error when "
                    "given a non-existent load path."
                ),
            ],
        }
    )
    request = "本地知识库问答；加载缺失文件时要有明确错误提示。"
    draft = {
        "launch": "script",
        "fixtures": [
            {"path": "sample.txt", "content": "机器学习基础。\n"},
        ],
        "cases": [
            {
                "case_id": "startup_help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "help ok",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "usage text",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_ok",
                "title": "Load sample",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/sample.txt"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "load ok",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "prints chunk count",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_nonexistent_file",
                "title": "Load a non-existent file and receive error",
                "kind": "negative",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/nonexistent.txt"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "1",
                                "basis": "Plan specifies non-zero exit for FileNotFoundError",
                            },
                            {
                                "kind": "stderr_contains",
                                "expected": "错误",
                                "basis": (
                                    "Plan specifies handling FileNotFoundError "
                                    "with user-friendly error message"
                                ),
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    startup = next(case for case in healed.draft.cases if case.case_id == "startup_help")
    assert startup.criterion_indices == ()
    missing = next(
        case for case in healed.draft.cases if case.case_id == "load_nonexistent_file"
    )
    expected = missing.steps[0].assertions[1].expected
    assert expected != "无法连接"
    assert any(
        token in expected
        for token in ("不存在", "找不到", "not found", "FileNotFound", "No such file")
    )


def test_ollama_http_observability_is_whitebox_suite_only():
    from backend.app.schemas.acceptance_plan import _is_engineering_whitebox_criterion

    text = (
        "The agent successfully makes at least one chat completion call to the "
        "configured Ollama endpoint during an 'ask' operation, observable via "
        "the LLM client's HTTP request."
    )
    assert _is_engineering_whitebox_criterion(text)


def test_heal_rewrites_brittle_tip_and_drops_unittest_case():
    project = _project()
    request = "本地会议纪要工具；模型不可用时要有清楚中文提示。"
    draft = {
        "launch": "script",
        "fixtures": [
            {
                "path": "sample.txt",
                "content": "会议编号：MTG-2024-001\n待办：张三 完成报告\n",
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
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "help exits 0",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "shows usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "remind_without_model",
                "title": "remind without model",
                "kind": "negative",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["remind", "{fixtures}/sample.txt", "--owner", "张三"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "should not crash",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "错误",
                                "basis": (
                                    "准则要求清楚中文提示，如包含'错误'或'失败'或'无法连接'"
                                ),
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "unittest_discover",
                "title": "all unit tests pass",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["-m", "unittest", "discover", "tests"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "unittest passes",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "OK",
                                "basis": "unittest prints OK",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    ids = [case.case_id for case in healed.draft.cases]
    assert "unittest_discover" not in ids
    assert "remind_without_model" in ids
    remind = next(case for case in healed.draft.cases if case.case_id == "remind_without_model")
    expected = remind.steps[0].assertions[1].expected
    assert expected == "无法连接"
    assert acceptance_case_feasibility_issues(
        healed.draft.cases, fixtures=healed.draft.fixtures, request=request
    ) == []


def test_feasibility_flags_unittest_case_and_brittle_tip():
    project = _project()
    request = "meeting agent"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "a.txt", "content": "会议编号：MTG-2024-001\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "bad_tip",
                "title": "tip",
                "kind": "negative",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["remind", "x"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "错误",
                                "basis": "generic tip only",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "unit",
                "title": "unit",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["pytest", "tests/"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "passed",
                                "basis": "pytest passed",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    issues = acceptance_case_feasibility_issues(
        plan.draft.cases, fixtures=plan.draft.fixtures, request=request
    )
    assert any("brittle tip/status" in item for item in issues)
    assert any("must not re-run pytest/unittest" in item for item in issues)


def test_reconcile_engineering_test_only_criterion():
    project = _project()
    request = "meeting agent"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "a.txt", "content": "会议编号：MTG-2024-001\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "import_ok",
                "title": "Import",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["import", "{fixtures}/a.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "MTG-2024-001",
                                "basis": "meeting id",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    review = AcceptanceReviewResponse(
        request_coverage="uncertain",
        request_reason="Missing pytest acceptance case for unit suite.",
        criteria=(
            CriterionReview(criterion_index=1, verdict="pass", reason="covered"),
            CriterionReview(
                criterion_index=2,
                verdict="uncertain",
                reason="No pytest/unittest CLI case covers the engineering suite.",
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(case_id="import_ok", verdict="pass", reason="ok"),
        ),
    )
    patched = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=project,
        acceptance_plan=plan,
    )
    assert patched.criteria[1].verdict == "pass"
    assert patched.request_coverage == "pass"


def test_reconcile_ollama_http_whitebox_criterion_false_positive():
    """Regression from 4a73: HTTP/Ollama observability is suite-only, not black-box."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI + Ollama",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Load docs and ask."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Load a document and ask a question with ModelGateway mock.",
                (
                    "The agent successfully makes at least one chat completion call to the "
                    "configured Ollama endpoint during an 'ask' operation, observable via "
                    "the LLM client's HTTP request."
                ),
            ],
        }
    )
    request = "本地知识库问答，ask 走 Ollama。"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "sample.txt", "content": "机器学习基础。\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "ask_ok",
                "title": "Ask with mock",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["ask", "什么是机器学习"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "机器",
                                "basis": "answer mentions topic",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    review = AcceptanceReviewResponse(
        request_coverage="uncertain",
        request_reason="Criterion 5 HTTP observability not proven in black-box cases.",
        criteria=(
            CriterionReview(criterion_index=1, verdict="pass", reason="covered"),
            CriterionReview(
                criterion_index=2,
                verdict="uncertain",
                reason=(
                    "No black-box case proves an HTTP request was actually made to the "
                    "Ollama endpoint / chat completion URL via the LLM client."
                ),
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(case_id="ask_ok", verdict="pass", reason="ok"),
        ),
    )
    patched = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=project,
        acceptance_plan=plan,
    )
    assert patched.criteria[1].verdict == "pass"
    assert "testing_and_repair" in patched.criteria[1].reason
    assert patched.request_coverage == "pass"


def _case_from_dict(payload: dict):
    from backend.app.schemas.acceptance_plan import AcceptanceCase

    return AcceptanceCase.model_validate_json(json.dumps(payload, ensure_ascii=False))


def test_heal_orphan_scratch_read_inserts_import_out_step():
    """Batch-style case that only reads scratch must gain a same-case producer."""
    from backend.app.schemas.acceptance_plan import heal_orphan_scratch_artifact_reads

    steps = [
        {
            "argv": [
                "python",
                "-c",
                "print(open('{scratch}/todos.json', encoding='utf-8').read())",
            ],
            "stdin": "",
            "timeout_seconds": 60,
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "read ok"},
                {
                    "kind": "json_exists",
                    "pointer": "/meetings",
                    "basis": "meetings metadata present",
                },
            ],
        },
    ]
    fixtures = [
        {"path": "meeting_001.txt", "content": "会议编号：MTG-2024-001\n"},
    ]
    case_payload = {
        "case_id": "import_persists_meeting_metadata",
        "title": "import persists metadata",
        "kind": "behavior",
        "criterion_indices": [1],
        "requires_model": False,
        "steps": steps,
    }
    before = acceptance_case_feasibility_issues(
        [_case_from_dict(case_payload)],
        fixtures=fixtures,
    )
    assert any("{scratch}/todos.json" in issue for issue in before)

    healed_steps = heal_orphan_scratch_artifact_reads(
        steps,
        fixtures=fixtures,
        case_id="import_persists_meeting_metadata",
        title="import persists metadata",
    )
    assert len(healed_steps) == 2
    assert healed_steps[0]["argv"] == [
        "import",
        "{fixtures}/meeting_001.txt",
        "--out",
        "{scratch}/todos.json",
    ]
    healed_payload = dict(case_payload)
    healed_payload["steps"] = healed_steps
    assert (
        acceptance_case_feasibility_issues(
            [_case_from_dict(healed_payload)],
            fixtures=fixtures,
        )
        == []
    )


def test_heal_orphan_scratch_read_seeds_fixture_when_empty():
    """Empty fixtures must not block orphan scratch heal (common in late batches)."""
    from backend.app.schemas.acceptance_plan import ensure_scratch_json_proof_steps

    case_payload = {
        "case_id": "import_persists_meeting_metadata",
        "title": "import persists metadata into todos",
        "kind": "behavior",
        "criterion_indices": [9],
        "requires_model": False,
        "steps": [
            {
                "argv": [
                    "python",
                    "-c",
                    "print(open('{scratch}/todos.json', encoding='utf-8').read())",
                ],
                "stdin": "",
                "timeout_seconds": 60,
                "assertions": [
                    {"kind": "exit_code", "expected": "0", "basis": "read ok"},
                    {
                        "kind": "json_exists",
                        "pointer": "/meetings",
                        "basis": "meetings metadata present",
                    },
                ],
            },
        ],
    }
    before = acceptance_case_feasibility_issues(
        [_case_from_dict(case_payload)],
        fixtures=[],
    )
    assert any("{scratch}/todos.json" in issue for issue in before)

    healed_cases, healed_fixtures = ensure_scratch_json_proof_steps(
        [case_payload],
        fixtures=[],
    )
    assert len(healed_fixtures) == 1
    assert healed_fixtures[0]["path"].endswith(".txt")
    assert len(healed_cases[0]["steps"]) == 2
    assert healed_cases[0]["steps"][0]["argv"][:1] == ["import"]
    assert "--out" in healed_cases[0]["steps"][0]["argv"]
    assert "{scratch}/todos.json" in healed_cases[0]["steps"][0]["argv"]
    assert (
        acceptance_case_feasibility_issues(
            [_case_from_dict(healed_cases[0])],
            fixtures=healed_fixtures,
        )
        == []
    )


def test_heal_injects_out_before_bare_scratch_json_read():
    from backend.app.schemas.acceptance_plan import heal_bare_scratch_artifact_reads

    steps = [
        {
            "argv": ["import", "{fixtures}/sample.txt"],
            "stdin": "",
            "timeout_seconds": 60,
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "import ok"},
                {
                    "kind": "stdout_contains",
                    "expected": "MTG-2024-001",
                    "basis": "prints meeting id",
                },
            ],
        },
        {
            "argv": [
                "python",
                "-c",
                "print(open('{scratch}/todos.json', encoding='utf-8').read())",
            ],
            "stdin": "",
            "timeout_seconds": 60,
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "read ok"},
                {
                    "kind": "json_exists",
                    "pointer": "/meetings",
                    "basis": "meetings metadata present",
                },
            ],
        },
    ]
    case_payload = {
        "case_id": "import_persists_meeting_metadata",
        "title": "import persists metadata",
        "kind": "behavior",
        "criterion_indices": [1],
        "requires_model": False,
        "steps": steps,
    }
    fixtures = [
        {"path": "sample.txt", "content": "会议编号：MTG-2024-001\n"},
    ]
    before = acceptance_case_feasibility_issues(
        [_case_from_dict(case_payload)],
        fixtures=fixtures,
    )
    assert any("{scratch}/todos.json" in issue for issue in before)

    healed_steps = heal_bare_scratch_artifact_reads(steps)
    assert healed_steps[0]["argv"] == [
        "import",
        "{fixtures}/sample.txt",
        "--out",
        "{scratch}/todos.json",
    ]
    healed_payload = dict(case_payload)
    healed_payload["steps"] = healed_steps
    assert (
        acceptance_case_feasibility_issues(
            [_case_from_dict(healed_payload)],
            fixtures=fixtures,
        )
        == []
    )


def test_store_flag_counts_as_scratch_write():
    case = _case_from_dict(
        {
            "case_id": "import_with_store",
            "title": "import with store",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "steps": [
                {
                    "argv": [
                        "import",
                        "{fixtures}/sample.txt",
                        "--store",
                        "{scratch}/todos.json",
                    ],
                    "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {
                            "kind": "stdout_contains",
                            "expected": "MTG-2024-001",
                            "basis": "id",
                        },
                    ],
                },
                {
                    "argv": [
                        "python",
                        "-c",
                        "print(open('{scratch}/todos.json', encoding='utf-8').read())",
                    ],
                    "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {
                            "kind": "json_exists",
                            "pointer": "",
                            "basis": "json body",
                        },
                    ],
                },
            ],
        }
    )
    fixtures = [{"path": "sample.txt", "content": "会议编号：MTG-2024-001\n"}]
    assert acceptance_case_feasibility_issues([case], fixtures=fixtures) == []


def test_heal_recognizes_python_main_py_import_as_producer():
    from backend.app.schemas.acceptance_plan import heal_bare_scratch_artifact_reads

    steps = [
        {
            "argv": [
                "python",
                "main.py",
                "import",
                "{fixtures}/sample.txt",
            ],
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "import ok"},
                {
                    "kind": "stdout_contains",
                    "expected": "MTG-2024-001",
                    "basis": "id",
                },
            ],
        },
        {
            "argv": [
                "python",
                "-c",
                "print(open('{scratch}/todos.json', encoding='utf-8').read())",
            ],
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "read ok"},
                {
                    "kind": "json_exists",
                    "pointer": "/meetings",
                    "basis": "meetings",
                },
            ],
        },
    ]
    healed = heal_bare_scratch_artifact_reads(steps)
    assert "--out" in healed[0]["argv"]
    assert "{scratch}/todos.json" in healed[0]["argv"]


def test_heal_orphan_when_case_already_has_four_steps():
    from backend.app.schemas.acceptance_plan import ensure_scratch_json_proof_steps

    read_step = {
        "argv": [
            "python",
            "-c",
            "print(open('{scratch}/todos.json', encoding='utf-8').read())",
        ],
        "stdin": "",
        "timeout_seconds": 30,
        "assertions": [
            {"kind": "exit_code", "expected": "0", "basis": "read ok"},
            {
                "kind": "json_exists",
                "pointer": "/meetings",
                "basis": "meetings",
            },
        ],
    }
    case_payload = {
        "case_id": "import_persists_meeting_metadata",
        "title": "import persists metadata",
        "kind": "behavior",
        "criterion_indices": [9],
        "requires_model": False,
        "steps": [dict(read_step) for _ in range(4)],
    }
    before = acceptance_case_feasibility_issues(
        [_case_from_dict(case_payload)],
        fixtures=[],
    )
    assert before
    healed_cases, healed_fixtures = ensure_scratch_json_proof_steps(
        [case_payload],
        fixtures=[],
    )
    assert healed_fixtures
    assert len(healed_cases[0]["steps"]) <= 4
    assert "--out" in healed_cases[0]["steps"][0]["argv"]
    assert (
        acceptance_case_feasibility_issues(
            [_case_from_dict(healed_cases[0])],
            fixtures=healed_fixtures,
        )
        == []
    )


def test_heal_acceptance_plan_rewrites_bare_scratch_case():
    project = ProjectPlan.model_validate(
        {
            "project_name": "meeting_agent",
            "description": "Meeting minutes organizer",
            "architecture_summary": "Pure Python CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Import minutes."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Import persists meeting metadata into todos.json.",
            ],
        }
    )
    request = "本地会议纪要；import 后 todos.json 含会议元数据。"
    draft = {
        "launch": "script",
        "fixtures": [
            {
                "path": "sample.txt",
                "content": "会议编号：MTG-2024-001\n待办：张三\n",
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
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "help",
                            },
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
                "case_id": "import_persists_meeting_metadata",
                "title": "import persists metadata",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["import", "{fixtures}/sample.txt"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "import ok",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "MTG-2024-001",
                                "basis": "meeting id",
                            },
                        ],
                    },
                    {
                        "argv": [
                            "python",
                            "-c",
                            "print(open('{scratch}/todos.json', encoding='utf-8').read())",
                        ],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "read ok",
                            },
                            {
                                "kind": "json_exists",
                                "pointer": "/meetings",
                                "basis": "meetings present",
                            },
                        ],
                    },
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    target = next(
        case
        for case in healed.draft.cases
        if case.case_id == "import_persists_meeting_metadata"
    )
    assert list(target.steps[0].argv) == [
        "import",
        "{fixtures}/sample.txt",
        "--out",
        "{scratch}/todos.json",
    ]
    assert (
        acceptance_case_feasibility_issues(
            healed.draft.cases,
            fixtures=healed.draft.fixtures,
            request=request,
        )
        == []
    )


def test_heal_empty_step_argv_docs_vs_drop():
    """Empty argv: docs probes may bind README; otherwise leave None for drop."""
    from backend.app.schemas.acceptance_plan import heal_empty_step_argv

    assert (
        heal_empty_step_argv(
            [],
            case_id="ask_without_context",
            title="Refuse without hits",
            fixtures=[],
        )
        is None
    )
    assert (
        heal_empty_step_argv(
            ["", "  "],
            case_id="ask_without_context",
            title="Refuse without hits",
            fixtures=[],
        )
        is None
    )
    filled = heal_empty_step_argv(
        [],
        case_id="readme_install",
        title="README install and run notes",
        case_kind="docs",
        fixtures=[],
    )
    assert filled is not None
    assert filled[:2] == ["python", "-c"]
    assert "README.md" in filled[-1]


def test_heal_drops_unhealable_empty_argv_case():
    """Non-docs empty argv cannot launch — drop the case instead of failing review."""
    request = "本地知识库问答 CLI，拒答要明确。"
    project = _project()
    draft = {
        "launch": "module",
        "fixtures": [{"path": "sample.txt", "content": "hello\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "prints usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_refuse",
                "title": "Refuse without context",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ask", "什么是人工智能？"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法根据现有知识库回答该问题",
                                "basis": "refusal string",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "broken_probe",
                "title": "Placeholder probe with no command",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "ok",
                                "basis": "placeholder",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    assert any("argv is empty" in item for item in acceptance_feasibility_issues(plan, request=request))
    healed = heal_acceptance_plan(plan, request=request)
    ids = {case.case_id for case in healed.draft.cases}
    assert "broken_probe" not in ids
    assert "ask_refuse" in ids
    assert acceptance_feasibility_issues(healed, request=request) == []


def test_heal_drops_llm_client_http_whitebox_cases():
    """HTTP/SDK white-box cases belong in engineering suite, not acceptance."""
    request = "本地知识库问答 CLI，拒答要明确。"
    project = _project()
    draft = {
        "launch": "module",
        "fixtures": [{"path": "sample.txt", "content": "hello\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "prints usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_refuse",
                "title": "Refuse without context",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ask", "什么是人工智能？"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法根据现有知识库回答该问题",
                                "basis": "refusal string",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "verify_llm_client_http",
                "title": "LLM client posts to chat completions",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "ok",
                                "basis": "mock urllib",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "verify_llm_client_usage",
                "title": "CLI ask exercises LLM client wiring",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ask", "hi"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法根据现有知识库回答该问题",
                                "basis": "refusal",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    ids = {case.case_id for case in healed.draft.cases}
    assert "verify_llm_client_http" not in ids
    assert "verify_llm_client_usage" not in ids
    assert "ask_refuse" in ids
    assert (
        acceptance_case_feasibility_issues(
            healed.draft.cases,
            fixtures=healed.draft.fixtures,
            request=request,
        )
        == []
    )


def test_token_file_scratch_write_does_not_require_json_oracle():
    """Title mentioning 'file' must not force json_* on .txt token outputs."""
    from backend.app.schemas.acceptance_plan import AcceptanceCase

    case = AcceptanceCase.model_validate_json(
        json.dumps(
            {
                "case_id": "approve_request",
                "title": "Approve subcommand writes hex token file",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "approve",
                            "req-1",
                            "--out",
                            "{scratch}/data/approval_token.txt",
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_not_contains",
                                "expected": "Traceback",
                                "basis": "no crash",
                            },
                        ],
                    }
                ],
            },
            ensure_ascii=False,
        )
    )
    issues = acceptance_case_feasibility_issues([case], fixtures=[], request="qa")
    assert not any("JSON content" in item for item in issues)


def test_ensure_scratch_json_proof_handles_json_plus_text_out_flags():
    """Double --out (json + txt) must still get a JSON stdout proof for the .json path."""
    from backend.app.schemas.acceptance_plan import ensure_scratch_json_proof_steps

    cases = [
        {
            "case_id": "ingest_export_index",
            "title": "Ingest and write index",
            "kind": "behavior",
            "criterion_indices": [1],
            "requires_model": False,
            "steps": [
                {
                    "argv": [
                        "import",
                        "{fixtures}/sample.txt",
                        "--out",
                        "{scratch}/data/index.json",
                        "--out",
                        "{scratch}/data/token.txt",
                    ],
                    "assertions": [
                        {"kind": "exit_code", "expected": "0", "basis": "ok"},
                        {
                            "kind": "stdout_not_contains",
                            "expected": "Traceback",
                            "basis": "no crash",
                        },
                    ],
                }
            ],
        }
    ]
    healed, _fixtures = ensure_scratch_json_proof_steps(
        cases,
        fixtures=[{"path": "sample.txt", "content": "hello\n"}],
    )
    steps = healed[0]["steps"]
    assert any(
        isinstance(item, dict)
        and isinstance(item.get("kind"), str)
        and item["kind"].startswith("json_")
        for step in steps
        if isinstance(step, dict)
        for item in (step.get("assertions") or [])
        if isinstance(item, dict)
    )
    # .txt out flag must not be the sole reason for a json_* requirement.
    joined = json.dumps(steps, ensure_ascii=False)
    assert "{scratch}/data/index.json" in joined


def test_heal_adds_json_proof_for_scratch_out_without_oracle():
    """Root cause from f675: --out {scratch}/....json without stdout json_* proof.

    Platform contract: json_* reads stdout only. Heal must add a read-back step
    (or last-resort json_exists) before independent review burns tokens.
    """
    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试；回答尽量带来源提示；无法回答时明确拒答。"
    )
    project = _project()
    draft = {
        "launch": "module",
        "fixtures": [{"path": "sample.txt", "content": "hello knowledge\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "prints usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ingest_export_index",
                "title": "Ingest local txt and export index JSON",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "import",
                            "{fixtures}/sample.txt",
                            "--out",
                            "{scratch}/data/index.json",
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_not_contains",
                                "expected": "Traceback",
                                "basis": "no crash",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    assert any(
        "JSON content" in item
        for item in acceptance_feasibility_issues(plan, request=request)
    )
    healed = heal_acceptance_plan(plan, request=request)
    export = next(
        case for case in healed.draft.cases if case.case_id == "ingest_export_index"
    )
    assert any(
        assertion.kind.startswith("json_")
        for step in export.steps
        for assertion in step.assertions
    )
    # Prefer follow-up stdout read-back when step budget allows.
    assert len(export.steps) >= 2 or any(
        assertion.kind.startswith("json_")
        for assertion in export.steps[0].assertions
    )
    assert acceptance_feasibility_issues(healed, request=request) == []


def test_acceptance_criteria_context_marks_whitebox_suite_only():
    from backend.app.agents.generator.acceptance_planning_service import (
        _acceptance_criteria_context,
        _batch_coverage_targets,
        _coverable_acceptance_criteria,
    )

    rows = _acceptance_criteria_context(
        [
            "CLI ask refuses when knowledge is empty.",
            "LLM client correctness: test_llm_client verifies that LLMClient.chat "
            "sends a POST request to {base_url}/v1/chat/completions by mocking "
            "urllib.request.urlopen.",
            "执行 pytest tests/ 全部测试通过，覆盖文档加载与 CLI 行为。",
            "执行 python main.py ask 'x' 返回含 [Source: a.md] 的回答。",
            "项目不依赖 sentence-transformers、torch 等重型 ML 库，仅通过 httpx 调用本地 API。",
            "项目中不存在任何 approval_token、requires_approval 或审批相关的代码。",
        ]
    )
    assert rows[0]["index"] == 1
    assert "acceptance_policy" not in rows[0]
    assert rows[1]["acceptance_policy"] == "engineering_suite_only"
    assert rows[2]["acceptance_policy"] == "engineering_suite_only"
    assert "acceptance_policy" not in rows[3]
    assert rows[4]["acceptance_policy"] == "engineering_suite_only"
    assert rows[5]["acceptance_policy"] == "engineering_suite_only"
    # Coverable batches must not include pytest/static indices (avoids covered=[]).
    coverable = _coverable_acceptance_criteria(rows)
    assert [row["index"] for row in coverable] == [1, 4]
    assert _batch_coverage_targets(coverable[:4]) == {1, 4}


def test_static_architecture_criteria_may_remain_uncovered():
    from backend.app.schemas.acceptance_plan import (
        _criterion_is_static_architecture_only,
        _criterion_skipped_in_acceptance_coverage,
    )

    dep = (
        "项目不依赖 sentence-transformers、torch 等重型 ML 库，"
        "仅通过 httpx 调用本地 API 完成向量化和推理。"
    )
    approval = (
        "项目中不存在任何 approval_token、requires_approval 或审批相关的代码、CLI 命令和测试。"
    )
    ungated = (
        "No approval workflow is required; both tools (load_local_documents and "
        "search_knowledge_base) are ungated and execute immediately."
    )
    heavy = (
        "项目不依赖 sentence-transformers, torch, tensorflow 等重型 ML 库，"
        "仅使用 httpx, numpy, pypdf 进行核心计算。"
    )
    # ed887 English phrasing that previously escaped detection.
    runs_without = (
        "The project runs without importing or requiring any heavy ML libraries "
        "such as torch, sentence-transformers, or tensorflow."
    )
    assert _criterion_is_static_architecture_only(dep)
    assert _criterion_is_static_architecture_only(approval)
    assert _criterion_is_static_architecture_only(ungated)
    assert _criterion_is_static_architecture_only(heavy)
    assert _criterion_is_static_architecture_only(runs_without)
    assert _criterion_skipped_in_acceptance_coverage(dep)
    assert _criterion_skipped_in_acceptance_coverage(ungated)
    assert _criterion_skipped_in_acceptance_coverage(heavy)
    assert _criterion_skipped_in_acceptance_coverage(runs_without)
    assert _criterion_skipped_in_acceptance_coverage(
        "运行 pytest 所有测试用例必须全部通过。"
    )
    assert not _criterion_skipped_in_acceptance_coverage(
        "通过 CLI 执行 load ./sample_docs 必须成功返回处理的文件数。"
    )


def test_expand_cli_subcommand_abbreviations_load_ask():
    """6723: argparse rejects argv heads like l/a — expand to load/ask."""
    from backend.app.schemas.acceptance_plan import (
        argv_has_cli_subcommand_abbreviation,
        expand_cli_subcommand_abbreviations,
    )

    assert argv_has_cli_subcommand_abbreviation(["l", "{fixtures}/a.txt"]) == "load"
    assert expand_cli_subcommand_abbreviations(
        ["l", "{fixtures}/sample.txt"],
        evidence="Running python -m src.main load <path>",
    ) == ["load", "{fixtures}/sample.txt"]
    assert expand_cli_subcommand_abbreviations(
        ["a", "What is the population of Tokyo?"],
        evidence="ask unrelated question",
    ) == ["ask", "What is the population of Tokyo?"]
    # Unknown single letter without evidence stays put for feasibility to catch.
    assert expand_cli_subcommand_abbreviations(["z", "x"], evidence="") == ["z", "x"]


def test_reconcile_abbreviated_argv_criterion_after_heal():
    """6723: stale CRIT fail about l/a must flip once heal expanded argv."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "src/main.py",
            "files": [
                {
                    "path": "src/main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["ask refusal."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "Running ask with an unrelated query prints the refusal message.",
            ],
        }
    )
    request = "本地知识库拒答"
    draft = {
        "launch": "module",
        "fixtures": [{"path": "sample.txt", "content": "x\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "ask_refusal",
                "title": "Refuse",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "chunks",
                            },
                        ],
                    },
                    {
                        "argv": ["ask", "What is the population of Tokyo?"],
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
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    review = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="ok",
        criteria=(
            CriterionReview(
                criterion_index=1,
                verdict="fail",
                reason=(
                    "The ask_refusal case uses invalid subcommands 'l' and 'a' "
                    "instead of 'load' and 'ask' in argv. argparse does not support "
                    "subcommand abbreviations by default."
                ),
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(
                case_id="ask_refusal",
                verdict="fail",
                reason=(
                    "Critical flaw: argv uses 'l' and 'a' instead of 'load' and 'ask'."
                ),
            ),
        ),
    )
    patched = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=project,
        acceptance_plan=plan,
    )
    assert patched.criteria[0].verdict == "pass"
    assert patched.cases[1].verdict == "pass"


def test_heal_expands_abbreviated_load_ask_argv():
    """Regression from 6723 ask_refusal using l/a instead of load/ask."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "src/main.py",
            "files": [
                {
                    "path": "src/main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["load and ask."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                (
                    "Running `python -m src.main ask \"<unrelated>\"` prints the "
                    "refusal message '抱歉，根据已有文档无法回答该问题。'"
                ),
            ],
        }
    )
    request = "本地知识库问答，无法回答时拒答。"
    draft = {
        "launch": "module",
        "fixtures": [{"path": "sample.txt", "content": "Paris is in France.\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "ask_refusal",
                "title": "Refuse unrelated",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["l", "{fixtures}/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "load ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "chunks",
                            },
                        ],
                    },
                    {
                        "argv": ["a", "What is the population of Tokyo?"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ask ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "无法回答该问题",
                                "basis": "refusal",
                            },
                        ],
                    },
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    refuse = next(c for c in healed.draft.cases if c.case_id == "ask_refusal")
    assert list(refuse.steps[0].argv)[0] == "load"
    assert list(refuse.steps[1].argv)[0] == "ask"
    assert acceptance_feasibility_issues(healed, request=request) == []


def test_english_static_dependency_and_approval_criteria_are_skipped():
    """6723 English allowlist / no-approval criteria must be suite-only."""
    from backend.app.schemas.acceptance_plan import (
        _criterion_is_static_architecture_only,
        _criterion_skipped_in_acceptance_coverage,
    )

    heavy = (
        "The project declares only httpx, pypdf, and pytest as third-party "
        "dependencies; no heavy ML stacks (sentence-transformers, torch, "
        "transformers, tensorflow, faiss-gpu, llama-cpp-python, vllm) appear "
        "in requirements.txt."
    )
    approval = (
        "No tool in the project sets requires_approval=true; neither the CLI "
        "nor any source file defines an approval_token field or an approve "
        "subcommand."
    )
    assert _criterion_is_static_architecture_only(heavy)
    assert _criterion_is_static_architecture_only(approval)
    assert _criterion_skipped_in_acceptance_coverage(heavy)
    assert _criterion_skipped_in_acceptance_coverage(approval)


def test_heal_bare_filename_citation_to_source_prefix():
    """757760: bare [test_doc.txt] must become [Source: …] when criteria require it."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["load and ask."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                (
                    "执行 python main.py ask --question <q> 返回包含 "
                    "`[Source: <filename>]` 格式来源提示的回答。"
                ),
            ],
        }
    )
    request = "本地知识库问答；自动化测试；带来源提示。"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "docs/test_doc.txt", "content": "Paris is France.\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "load_and_ask_known",
                "title": "Load and ask",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["load", "--path", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "chunks",
                            },
                        ],
                    },
                    {
                        "argv": [
                            "ask",
                            "--question",
                            "What is the capital of France?",
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "[test_doc.txt]",
                                "basis": "citation leaf",
                            },
                        ],
                    },
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    ask = next(c for c in healed.draft.cases if c.case_id == "load_and_ask_known")
    cite = ask.steps[1].assertions[1].expected or ""
    assert cite.startswith("[Source:")
    assert "test_doc.txt" in cite
    assert acceptance_feasibility_issues(healed, request=request) == []


def test_reconcile_automated_testing_request_coverage_false_positive():
    """757760: missing pytest acceptance case is not a request_coverage fail."""
    project = _project()
    request = "研发本地知识库问答 Agent：命令行入口；自动化测试；带来源提示。"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "a.txt", "content": "hi\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "import_ok",
                "title": "Import",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["import", "{fixtures}/a.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "hi",
                                "basis": "content",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    review = AcceptanceReviewResponse(
        request_coverage="fail",
        request_reason=(
            "The user request explicitly requires '自动化测试' (automated testing). "
            "While the project plan includes test files, the acceptance plan contains "
            "no case that runs pytest."
        ),
        criteria=(
            CriterionReview(criterion_index=1, verdict="pass", reason="ok"),
            CriterionReview(criterion_index=2, verdict="pass", reason="ok"),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(case_id="import_ok", verdict="pass", reason="ok"),
        ),
    )
    patched = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=project,
        acceptance_plan=plan,
    )
    assert patched.request_coverage == "pass"


def test_reconcile_index_status_success_after_heal_false_positive():
    """47612: stale review about missing success must flip once heal added it."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Load docs."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "load prints index_status: success and document_count.",
            ],
        }
    )
    request = "本地知识库"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "test.txt", "content": "doc\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "title": "Load",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "/index_status",
                                "expected": '"success"',
                                "basis": "index_status success",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    review = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="ok",
        criteria=(
            CriterionReview(
                criterion_index=1,
                verdict="fail",
                reason=(
                    "Case load_documents_success checks for presence of keys "
                    "index_status via stdout_contains, but never asserts the value "
                    "success for index_status. The json_exists '/0' pointer only checks "
                    "existence of a first array element."
                ),
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(
                case_id="load_documents_success",
                verdict="fail",
                reason=(
                    "Assertions check for presence of keys index_status but never "
                    "assert the value success. The json_exists '/0' pointer only checks "
                    "existence of a first array element."
                ),
            ),
        ),
    )
    patched = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=project,
        acceptance_plan=plan,
    )
    assert patched.criteria[0].verdict == "pass"
    assert patched.cases[1].verdict == "pass"


def test_reconcile_static_heavy_dependency_criterion_false_positive():
    """Regression from 47612: requirements.txt / torch ban is not black-box."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Load and ask."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "load prints index_status: success.",
                (
                    "项目不依赖 sentence-transformers, torch, tensorflow 等重型 ML 库，"
                    "仅使用 httpx, numpy, pypdf 进行核心计算。"
                ),
            ],
        }
    )
    request = "本地知识库问答，轻量依赖。"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "a.txt", "content": "hello\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "case_id": "load_ok",
                "title": "Load",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "success",
                                "basis": "index_status success",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    review = AcceptanceReviewResponse(
        request_coverage="pass",
        request_reason="ok",
        criteria=(
            CriterionReview(criterion_index=1, verdict="pass", reason="covered"),
            CriterionReview(
                criterion_index=2,
                verdict="fail",
                reason=(
                    "No case verifies that requirements.txt excludes "
                    "sentence-transformers, torch, or tensorflow."
                ),
            ),
        ),
        cases=(
            CaseReview(case_id="startup_help", verdict="pass", reason="ok"),
            CaseReview(case_id="load_ok", verdict="pass", reason="ok"),
        ),
    )
    patched = reconcile_platform_mockability(
        review,
        request=request,
        project_plan=project,
        acceptance_plan=plan,
    )
    assert patched.criteria[1].verdict == "pass"
    assert "static" in patched.criteria[1].reason.casefold() or "dependency" in (
        patched.criteria[1].reason.casefold()
    )


def test_rewrite_json_cli_meta_does_not_emit_slash_zero_for_load_success():
    """Meta rewrite must not invent json_exists '/0' for load index_status proofs."""
    from backend.app.schemas.acceptance_plan import rewrite_json_cli_meta_contains

    fixed = rewrite_json_cli_meta_contains(
        {
            "kind": "stdout_contains",
            "expected": "success",
            "basis": "Load should report index_status success",
        },
        argv=["load", "{fixtures}/docs"],
        title="Load documents success",
        case_id="load_documents_success",
        case_kind="behavior",
    )
    assert fixed is not None
    assert fixed["kind"] == "stdout_contains"
    assert fixed["expected"] == "index_status: success"
    assert "pointer" not in fixed


def test_heal_load_index_status_success_oracles():
    """Regression from 47612: key-name / json_exists '/0' must become success."""
    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI",
            "entrypoint": "main.py",
            "files": [
                {
                    "path": "main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["Load docs."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                (
                    "执行 python main.py load <test_dir> 成功加载文档，CLI 输出包含 "
                    "index_status: success 及正确的 document_count 和 chunk_count。"
                ),
            ],
        }
    )
    request = "本地知识库问答"
    draft = {
        "launch": "script",
        "fixtures": [{"path": "test.txt", "content": "doc\n"}],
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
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
                "title": "Load documents",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "index_status",
                                "basis": "index_status key present",
                            },
                            {
                                "kind": "json_exists",
                                "pointer": "/0",
                                "basis": "index_status success payload",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "document_count",
                                "basis": "count key",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    load = next(c for c in healed.draft.cases if c.case_id == "load_documents_success")
    kinds_expected = [
        (a.kind, a.expected, getattr(a, "pointer", None)) for a in load.steps[0].assertions
    ]
    assert any(
        kind == "json_equals"
        and expected == '"success"'
        and pointer == "/index_status"
        for kind, expected, pointer in kinds_expected
    ) or any(
        kind == "stdout_contains"
        and isinstance(expected, str)
        and "success" in expected
        and "index_status" in expected
        for kind, expected, _ in kinds_expected
    )
    assert not any(
        kind == "stdout_contains" and expected == "index_status"
        for kind, expected, _ in kinds_expected
    )
    assert not any(
        kind == "json_exists" and str(pointer or "") in {"/0", "0", "/"}
        for kind, _expected, pointer in kinds_expected
    )


def test_heal_strips_load_out_history_and_credits_chat_data_dir():
    from backend.app.schemas.acceptance_plan import (
        _scratch_paths_written,
        ensure_scratch_json_proof_steps,
        heal_strip_bogus_chat_history_out_flags,
    )

    chat_argv = ["chat", "--data-dir", "{scratch}/data"]
    assert "{scratch}/data/history.json" in _scratch_paths_written(chat_argv)

    steps = [
        {
            "argv": [
                "load",
                "{fixtures}/sample.txt",
                "--data-dir",
                "{scratch}/data",
                "--out",
                "{scratch}/data/history.json",
            ],
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "load ok"},
                {
                    "kind": "stdout_contains",
                    "expected": "status=success",
                    "basis": "load status",
                },
            ],
        },
        {
            "argv": chat_argv,
            "stdin": "What is Python?\nexit\n",
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "chat ok"},
                {
                    "kind": "stdout_contains",
                    "expected": "来源：",
                    "basis": "citation",
                },
            ],
        },
        {
            "argv": [
                "python",
                "-c",
                (
                    "import json; data=json.load(open('{scratch}/data/history.json', "
                    "encoding='utf-8')); user_msgs=[m for m in data if m['role']=='user']; "
                    "print(json.dumps({'user_count': len(user_msgs)}))"
                ),
            ],
            "assertions": [
                {"kind": "exit_code", "expected": "0", "basis": "probe ok"},
                {
                    "kind": "json_equals",
                    "pointer": "/user_count",
                    "expected": "2",
                    "basis": "two turns",
                },
            ],
        },
    ]
    stripped = heal_strip_bogus_chat_history_out_flags(steps)
    assert "--out" not in stripped[0]["argv"]
    assert "{scratch}/data/history.json" not in stripped[0]["argv"]
    assert stripped[0]["argv"][:2] == ["load", "{fixtures}/sample.txt"]

    cases, fixtures = ensure_scratch_json_proof_steps(
        [
            {
                "case_id": "chat_history_persistence",
                "kind": "persistence",
                "title": "chat history",
                "criterion_indices": [1],
                "requires_model": True,
                "steps": steps,
            }
        ],
        fixtures=[{"path": "sample.txt", "content": "Python is a language.\n"}],
    )
    load_argv = cases[0]["steps"][0]["argv"]
    assert "--out" not in load_argv
    assert "{scratch}/data/history.json" not in load_argv
    # Chat remains the credited writer; no synthesized load --out history.
    assert any(
        _scratch_paths_written(step["argv"]) & {"{scratch}/data/history.json"}
        for step in cases[0]["steps"]
        if isinstance(step.get("argv"), list)
    )


def test_suggest_citation_bracket_uses_prior_step_document():
    suggestion = suggest_contains_expected(
        case_id="ask_with_citation",
        case_kind="behavior",
        assertion_kind="stdout_contains",
        argv=["ask", "--query", "what is this"],
        case_argv=[
            "ingest",
            "--paths",
            "{scratch}/notes.md",
            "--index-dir",
            "{scratch}/idx",
            "ask",
            "--query",
            "what is this",
        ],
        title="Ask with source citation",
        basis="Printed answer must include a [filename] citation",
        fixtures=[],
        expected="[",
    )
    # Title says "source citation" → prefer [Source: leaf] over bare [leaf].
    assert suggestion == "[Source: notes.md]"


def test_heal_rewrites_lone_bracket_citation_oracle():
    request = (
        "研发本地知识库问答 Agent：加载文档、检索并回答；"
        "回答需带来源提示；无法回答时明确拒答。"
    )
    project = _project()
    draft = {
        "launch": "script",
        "fixtures": [],
        "cases": [
            {
                "case_id": "startup_help",
                "kind": "startup",
                "title": "Help",
                "requires_model": False,
                "criterion_indices": [],
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "help ok",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "usage text",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_with_citation",
                "kind": "behavior",
                "title": "Ask with citation",
                "requires_model": True,
                "criterion_indices": [1],
                "steps": [
                    {
                        "argv": [
                            "ingest",
                            "--paths",
                            "{fixtures}/sample.txt",
                            "--index-dir",
                            "{scratch}/idx",
                        ],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "ingest ok",
                            },
                            {
                                "kind": "json_equals",
                                "pointer": "/ingestion_status",
                                "expected": "\"success\"",
                                "basis": "ingest status success",
                            },
                        ],
                    },
                    {
                        "argv": [
                            "ask",
                            "--query",
                            "what does the sample say",
                            "--index-dir",
                            "{scratch}/idx",
                        ],
                        "assertions": [
                            {
                                "kind": "exit_code",
                                "expected": "0",
                                "basis": "ask ok",
                            },
                            {
                                "kind": "stdout_contains",
                                "expected": "[",
                                "basis": "answer includes [filename] citation",
                            },
                        ],
                    },
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    citation = next(
        case for case in healed.draft.cases if case.case_id == "ask_with_citation"
    )
    expected = citation.steps[1].assertions[1].expected or ""
    # Request asks for 来源提示 → heal uses [来源: sample.txt], not bare [sample.txt].
    assert expected.startswith("[来源:")
    assert "sample.txt" in expected
    assert acceptance_feasibility_issues(healed, request=request) == []


def test_heal_37bf_style_meta_placeholder_oracles():
    """Regression from 37bf: [filename]/pending/hints/Config/no-gating + ingest pointer."""
    from backend.app.schemas.acceptance_plan import _is_meta_placeholder_expected

    assert _is_meta_placeholder_expected("[filename]")
    assert _is_meta_placeholder_expected("[Source: filename]")
    assert _is_meta_placeholder_expected("Source: filename")
    assert _is_meta_placeholder_expected("no-gating")
    assert _is_meta_placeholder_expected("hints")
    assert not _is_meta_placeholder_expected("无法回答")
    assert not _is_meta_placeholder_expected("[python_gil.txt]")
    assert not _is_meta_placeholder_expected("[Source: python_gil.txt]")

    project = ProjectPlan.model_validate(
        {
            "project_name": "kb_qa",
            "description": "Local KB QA",
            "architecture_summary": "CLI + Ollama",
            "entrypoint": "src/main.py",
            "files": [
                {
                    "path": "src/main.py",
                    "kind": "source",
                    "purpose": "CLI",
                    "implementation_requirements": ["ingest and ask."],
                }
            ],
            "dependencies": [],
            "acceptance_criteria": [
                "ingest outputs JSON with ingestion_status='success'.",
                "ask returns source citations matching ingested files.",
                (
                    "unrelated ask outputs exact refusal: "
                    "'I cannot answer this question based on the provided context.'"
                ),
                "Automated tests in tests/ pass without requiring a live Ollama instance.",
                (
                    "OLLAMA_HOST and AGENT_MODEL env overrides are read "
                    "(custom host/model values)."
                ),
                (
                    "No approval tokens, approval CLI commands, or approval.py files "
                    "exist in the project."
                ),
            ],
        }
    )
    request = "本地知识库问答，引用与拒答，环境变量可配置，无审批门控。"
    draft = {
        "launch": "script",
        "fixtures": [
            {
                "path": "docs/python_gil.txt",
                "content": "Python Global Interpreter Lock\n",
            }
        ],
        "cases": [
            {
                "case_id": "startup_cli_help",
                "title": "Help",
                "kind": "startup",
                "criterion_indices": [],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "ingest",
                                "basis": "usage",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ingest_fixture_files",
                "title": "Ingest",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["ingest", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": '"success"',
                                "basis": "ingestion_status='success'",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_with_source_citations",
                "title": "Cite",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["ingest", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": "0",
                                "basis": "ingest success",
                            },
                        ],
                    },
                    {
                        "argv": ["ask", "What is GIL?"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "[filename]",
                                "basis": "source citations matching ingested files",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "ask_unrelated_refusal",
                "title": "Refuse",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": True,
                "steps": [
                    {
                        "argv": ["ingest", "{fixtures}/docs"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "json_equals",
                                "pointer": "",
                                "expected": "0",
                                "basis": "ingest ok",
                            },
                        ],
                    },
                    {
                        "argv": ["ask", "What is the capital of France?"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "pending",
                                "basis": "exact refusal phrase when context is unrelated",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "test_suite_prerequisite_check",
                "title": "Suite",
                "kind": "behavior",
                "criterion_indices": [4],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["--help"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "help only",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "verify_env_var_defaults_and_overrides",
                "title": "Env",
                "kind": "behavior",
                "criterion_indices": [5],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "from src.config import OLLAMA_HOST; print(OLLAMA_HOST)",
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "11434",
                                "basis": "default host",
                            },
                        ],
                    },
                    {
                        "argv": [
                            "python",
                            "-c",
                            (
                                "import os; os.environ['OLLAMA_HOST']='http://custom:9999'; "
                                "from src.config import OLLAMA_HOST; print(OLLAMA_HOST)"
                            ),
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "hints",
                                "basis": "env override host",
                            },
                        ],
                    },
                    {
                        "argv": [
                            "python",
                            "-c",
                            (
                                "import os; os.environ['AGENT_MODEL']='custom-model'; "
                                "from src.config import AGENT_MODEL; print(AGENT_MODEL)"
                            ),
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "Config",
                                "basis": "env override model",
                            },
                        ],
                    },
                ],
            },
            {
                "case_id": "verify_no_approval_gating",
                "title": "No approval",
                "kind": "behavior",
                "criterion_indices": [6],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            (
                                "import os; print('No approval.py found' "
                                "if not os.path.exists('src/approval.py') "
                                "else 'Found approval.py')"
                            ),
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "no-gating",
                                "basis": "no approval.py",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    by_id = {case.case_id: case for case in healed.draft.cases}
    assert "test_suite_prerequisite_check" not in by_id
    assert "verify_no_approval_gating" not in by_id

    ingest = by_id["ingest_fixture_files"]
    assert ingest.steps[0].assertions[1].kind == "stdout_contains"
    assert ingest.steps[0].assertions[1].expected == "index_status: success"

    cite = by_id["ask_with_source_citations"]
    assert cite.steps[0].assertions[1].kind == "stdout_contains"
    assert cite.steps[0].assertions[1].expected == "index_status: success"
    cite_exp = cite.steps[1].assertions[1].expected or ""
    assert "[filename]" not in cite_exp
    assert "Source: filename" not in cite_exp
    assert "python_gil.txt" in cite_exp

    refuse = by_id["ask_unrelated_refusal"]
    refuse_exp = refuse.steps[1].assertions[1].expected or ""
    assert "pending" not in refuse_exp.casefold()
    assert "cannot answer" in refuse_exp.casefold()

    env = by_id["verify_env_var_defaults_and_overrides"]
    assert env.steps[1].assertions[1].expected == "http://custom:9999"
    assert env.steps[2].assertions[1].expected == "custom-model"

    assert acceptance_feasibility_issues(healed, request=request) == []


def test_heal_kb_out_glitch_and_no_subcommand_empty_argv():
    """ba851: --kb --out path and python -c no_subcommand must heal cleanly."""
    from backend.app.schemas.acceptance_plan import (
        _ensure_argv_writes_scratch,
        _scratch_paths_written,
        heal_stolen_path_flag_out_glitch,
    )

    assert heal_stolen_path_flag_out_glitch(
        ["load", "{fixtures}/doc.txt", "--kb", "--out", "{scratch}/kb.json"]
    ) == ["load", "{fixtures}/doc.txt", "--kb", "{scratch}/kb.json"]
    assert "{scratch}/kb.json" in _scratch_paths_written(
        ["load", "{fixtures}/doc.txt", "--kb", "{scratch}/kb.json"]
    )
    # Do not re-insert --out in front of an existing --kb value.
    assert _ensure_argv_writes_scratch(
        ["load", "{fixtures}/doc.txt", "--kb", "{scratch}/kb.json"],
        "{scratch}/kb.json",
    ) == ["load", "{fixtures}/doc.txt", "--kb", "{scratch}/kb.json"]

    request = (
        "本地知识库问答 CLI：load/ask/interactive，知识库存为 JSON；"
        "无子命令应非零退出。"
    )
    project = ProjectPlan.model_validate(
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
            "acceptance_criteria": [
                "Running 'python main.py load <path-to-txt> --kb <scratch>/kb.json' exits 0.",
                "Running 'python main.py' with no subcommand exits non-zero.",
                "Ask against a missing kb exits 0 and prints 无法回答.",
            ],
        }
    )
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "doc_sample.txt",
                "content": "Python是一种广泛使用的高级编程语言。\n",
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "help",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_txt",
                "title": "Load txt into kb",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "load",
                            "{fixtures}/doc_sample.txt",
                            "--kb",
                            "--out",
                            "{scratch}/kb.json",
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "prints chunk count",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "no_subcommand",
                "title": "No subcommand exits non-zero",
                "kind": "negative",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "python",
                            "-c",
                            "import sys; sys.argv=['main.py']; from main import main; main()",
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "2", "basis": "argparse"},
                            {
                                "kind": "stderr_contains",
                                "expected": "usage",
                                "basis": "usage error",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "ask_no_context",
                "title": "Ask missing kb refuses",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "ask",
                            "any question",
                            "--kb",
                            "{scratch}/nonexistent.json",
                        ],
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
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    healed = heal_acceptance_plan(plan, request=request)
    by_id = {case.case_id: case for case in healed.draft.cases}

    load_argv = list(by_id["load_txt"].steps[0].argv)
    assert load_argv == [
        "load",
        "{fixtures}/doc_sample.txt",
        "--kb",
        "{scratch}/kb.json",
    ]

    no_sub = by_id["no_subcommand"]
    assert list(no_sub.steps[0].argv) == []
    assert 2 in no_sub.criterion_indices

    ask_steps = by_id["ask_no_context"].steps
    assert len(ask_steps) == 1
    assert list(ask_steps[0].argv) == [
        "ask",
        "any question",
        "--kb",
        "{scratch}/nonexistent.json",
    ]

    assert acceptance_feasibility_issues(healed, request=request) == []


def test_heal_ed887_pdf_text_and_drops_heavy_ml_import_probe():
    """Root fix for ed887: extractable PDF + strip static heavy-ML acceptance case."""
    from backend.app.schemas.acceptance_plan import (
        _pdf_has_extractable_text,
        _token_in_blob,
    )

    assert not _token_in_blob("no_heavy_ml_imports libraries", "im")
    assert _token_in_blob("no email or im services", "im")

    empty_pdf = (
        "%PDF-1.4\n"
        "1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        "2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        "3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]>>endobj\n"
        "xref\n0 4\n0000000000 65535 f \ntrailer<</Size 4/Root 1 0 R>>\n"
        "startxref\n9\n%%EOF\n"
    )
    assert not _pdf_has_extractable_text(empty_pdf)

    request = (
        "研发一个可独立运行的本地知识库问答 Agent：支持加载本地文档、检索相关片段并回答；"
        "命令行入口；自动化测试；回答需尽量带来源提示；无法回答时明确拒答。"
    )
    project = ProjectPlan.model_validate(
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
            "acceptance_criteria": [
                "Running python main.py load <path_to_txt_file> indexes the document.",
                "Running python main.py load <path_to_pdf_file> extracts text and indexes it.",
                (
                    "The project runs without importing or requiring any heavy ML libraries "
                    "such as torch, sentence-transformers, or tensorflow."
                ),
            ],
        }
    )
    draft = {
        "launch": "module",
        "fixtures": [
            {
                "path": "sample.txt",
                "content": "Artificial intelligence sample document.\n",
            },
            {"path": "sample.pdf", "content": empty_pdf},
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
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "usage",
                                "basis": "help",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_txt_file",
                "title": "Load txt",
                "kind": "behavior",
                "criterion_indices": [1],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/sample.txt"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "chunk count",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "load_pdf_file",
                "title": "Load pdf",
                "kind": "behavior",
                "criterion_indices": [2],
                "requires_model": False,
                "steps": [
                    {
                        "argv": ["load", "{fixtures}/sample.pdf"],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "chunk",
                                "basis": "chunk count",
                            },
                        ],
                    }
                ],
            },
            {
                "case_id": "no_heavy_ml_imports",
                "title": "Project CLI starts without heavy ML libraries",
                "kind": "behavior",
                "criterion_indices": [3],
                "requires_model": False,
                "steps": [
                    {
                        "argv": [
                            "-c",
                            (
                                "import sys; import main; "
                                "assert 'torch' not in sys.modules; "
                                "print('OK')"
                            ),
                        ],
                        "assertions": [
                            {"kind": "exit_code", "expected": "0", "basis": "ok"},
                            {
                                "kind": "stdout_contains",
                                "expected": "OK",
                                "basis": "prints OK if no heavy ML libraries are imported",
                            },
                        ],
                    }
                ],
            },
        ],
    }
    plan = _plan_from_draft(draft, request=request, project=project)
    # Before heal, empty PDF + import probe are feasibility issues.
    pre = acceptance_feasibility_issues(plan, request=request)
    assert any("extractable text" in item for item in pre)
    assert any("heavy-ML" in item or "sys.modules" in item for item in pre)

    healed = heal_acceptance_plan(plan, request=request)
    by_id = {case.case_id: case for case in healed.draft.cases}
    assert "no_heavy_ml_imports" not in by_id
    assert "load_pdf_file" in by_id

    pdf = next(
        fixture
        for fixture in healed.draft.fixtures
        if fixture.path.casefold().endswith(".pdf")
    )
    assert _pdf_has_extractable_text(pdf.content)
    assert acceptance_feasibility_issues(healed, request=request) == []
