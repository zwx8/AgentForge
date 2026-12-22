from __future__ import annotations

import ast
import keyword
import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

from backend.app.schemas.project_plan import (
    ProjectInterface,
    ProjectPlan,
)


class ConsistencyIssueCode(StrEnum):
    """Machine-readable project consistency diagnostics."""

    INVALID_INTERFACE_NAME = "invalid_interface_name"
    INVALID_INTERFACE_SIGNATURE = "invalid_interface_signature"
    INTERFACE_NAME_MISMATCH = "interface_name_mismatch"
    NON_PYTHON_INTERFACE = "non_python_interface"
    MODULE_PACKAGE_CONFLICT = "module_package_conflict"
    NORMALIZED_INTERFACE_CONFLICT = "normalized_interface_conflict"
    UNIMPLEMENTED_CLAIMED_CAPABILITY = "unimplemented_claimed_capability"


_CLAIMED_CAPABILITY_PATTERNS = (
    re.compile(
        r"(?:internal\s+)?(?:gated\s+)?(?:tool|operation|capability)\s+"
        r"[`'\"]?([a-z][a-z0-9_]{3,})[`'\"]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:internal\s+)?gated\s+[ `'\"]*([a-z][a-z0-9_]{3,})[ `'\"]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"[`'\"]([a-z][a-z0-9_]{3,})[`'\"]\s+"
        r"(?:tool|operation|capability)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([a-z][a-z0-9_]{3,})\s+(?:tool|operation|capability)\b",
        re.IGNORECASE,
    ),
    re.compile(r"`([a-z][a-z0-9_]{3,})`"),
)

_CLAIM_STOPWORDS = frozenset(
    {
        "project",
        "python",
        "readme",
        "schema",
        "sqlite",
        "json",
        "http",
        "https",
        "true",
        "false",
        "none",
        "null",
        "main",
        "test",
        "tests",
        "input",
        "output",
        "status",
        "error",
        "token",
        "actor",
        "role",
        "sales",
        "manager",
        "customer",
        "follow_up",
        "opportunity",
        "local_id",
        "object_type",
        "external_id",
        "page_size",
        "dry_run",
    }
)


@dataclass(frozen=True, slots=True)
class ProjectPlanConsistencyIssue:
    """One deterministic engineering contract violation."""

    code: ConsistencyIssueCode
    path: str
    message: str
    interface_name: str | None = None

    def to_payload(self) -> dict:
        return {
            "code": self.code.value,
            "path": self.path,
            "message": self.message,
            "interface_name": self.interface_name,
        }

    def to_feedback(self) -> str:
        location = self.path

        if self.interface_name is not None:
            location += f"::{self.interface_name}"

        return f"[{self.code.value}] {location}: {self.message}"


@dataclass(frozen=True, slots=True)
class ProjectPlanConsistencyResult:
    """Immutable result of deterministic plan validation."""

    project_name: str
    issues: tuple[ProjectPlanConsistencyIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_feedback(self) -> str:
        return "\n".join(issue.to_feedback() for issue in self.issues)

    def to_payload(self) -> dict:
        return {
            "project_name": self.project_name,
            "passed": self.passed,
            "issue_count": self.issue_count,
            "issues": [issue.to_payload() for issue in self.issues],
        }


class ProjectPlanConsistencyError(ValueError):
    """Raised when deterministic consistency validation fails."""

    def __init__(
        self,
        result: ProjectPlanConsistencyResult,
    ) -> None:
        self.result = result

        super().__init__("Project plan consistency validation failed:\n" + result.to_feedback())


class ProjectPlanConsistencyValidator:
    """Validate deterministic Python engineering contracts.

    This validator does not infer business requirements,
    select frameworks, install dependencies or execute code.
    """

    @classmethod
    def validate(
        cls,
        project_plan: ProjectPlan,
    ) -> None:
        result = cls.analyze(project_plan)

        if not result.passed:
            raise ProjectPlanConsistencyError(result)

    @classmethod
    def collect_issues(
        cls,
        project_plan: ProjectPlan,
    ) -> tuple[ProjectPlanConsistencyIssue, ...]:
        return cls.analyze(project_plan).issues

    @classmethod
    def analyze(
        cls,
        project_plan: ProjectPlan,
    ) -> ProjectPlanConsistencyResult:
        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")

        snapshot = ProjectPlan.model_validate(project_plan.model_dump(mode="python"))

        issues: list[ProjectPlanConsistencyIssue] = []

        cls._check_interfaces(
            snapshot,
            issues,
        )

        cls._check_module_package_conflicts(
            snapshot,
            issues,
        )

        cls._check_claimed_capabilities(
            snapshot,
            issues,
        )

        return ProjectPlanConsistencyResult(
            project_name=snapshot.project_name,
            issues=tuple(issues),
        )

    @classmethod
    def _file_corpus(cls, project_plan: ProjectPlan) -> str:
        parts: list[str] = []
        for file in project_plan.files:
            parts.append(file.path)
            parts.append(file.purpose)
            parts.extend(file.implementation_requirements)
            for interface in file.interfaces:
                parts.append(interface.name)
                parts.append(interface.signature)
                parts.append(interface.description)
        return "\n".join(parts).casefold()

    @classmethod
    def _claimed_capability_names(cls, project_plan: ProjectPlan) -> tuple[str, ...]:
        claim_text = "\n".join(
            [
                project_plan.description,
                project_plan.architecture_summary,
                *project_plan.acceptance_criteria,
            ]
        )
        found: list[str] = []
        seen: set[str] = set()
        for pattern in _CLAIMED_CAPABILITY_PATTERNS:
            for match in pattern.finditer(claim_text):
                name = match.group(1).casefold()
                if (
                    name in _CLAIM_STOPWORDS
                    or "_" not in name
                    or name in seen
                ):
                    continue
                seen.add(name)
                found.append(name)
        return tuple(found)

    @classmethod
    def _check_claimed_capabilities(
        cls,
        project_plan: ProjectPlan,
        issues: list[ProjectPlanConsistencyIssue],
    ) -> None:
        """Reject high-level claims that never land in any planned file."""
        corpus = cls._file_corpus(project_plan)
        for name in cls._claimed_capability_names(project_plan):
            if name in corpus:
                continue
            issues.append(
                ProjectPlanConsistencyIssue(
                    code=ConsistencyIssueCode.UNIMPLEMENTED_CLAIMED_CAPABILITY,
                    path="project-level",
                    message=(
                        f"Capability {name!r} is promised in description/"
                        "architecture/acceptance criteria but no planned file "
                        "mentions it in path, purpose, interfaces, or "
                        "implementation requirements. Either add the concrete "
                        "files/interfaces/tests in this plan, or remove the claim."
                    ),
                )
            )

    @classmethod
    def _check_interfaces(
        cls,
        project_plan: ProjectPlan,
        issues: list[ProjectPlanConsistencyIssue],
    ) -> None:
        for file in project_plan.files:
            if not file.interfaces:
                continue

            if PurePosixPath(file.path).suffix != ".py":
                issues.append(
                    ProjectPlanConsistencyIssue(
                        code=ConsistencyIssueCode.NON_PYTHON_INTERFACE,
                        path=file.path,
                        message=("Python public interfaces must belong to Python files."),
                    )
                )
                continue

            normalized_names: set[str] = set()

            class_names = set()
            for interface in file.interfaces:
                try:
                    node = cls.parse_named_signature(interface.name, interface.signature)
                    if isinstance(node, ast.ClassDef) and node.name == unicodedata.normalize(
                        "NFKC", interface.name
                    ):
                        class_names.add(node.name)
                except (SyntaxError, ValueError, RecursionError):
                    pass

            for interface in file.interfaces:
                if (
                    "." in interface.name
                    and unicodedata.normalize("NFKC", interface.name.split(".")[0])
                    not in class_names
                ):
                    issues.append(
                        ProjectPlanConsistencyIssue(
                            code=ConsistencyIssueCode.INVALID_INTERFACE_NAME,
                            path=file.path,
                            interface_name=interface.name,
                            message="Method requires a declared owning class in the same file.",
                        )
                    )
                    continue
                normalized_name = unicodedata.normalize(
                    "NFKC",
                    interface.name,
                )

                if normalized_name in normalized_names:
                    issues.append(
                        ProjectPlanConsistencyIssue(
                            code=(ConsistencyIssueCode.NORMALIZED_INTERFACE_CONFLICT),
                            path=file.path,
                            interface_name=interface.name,
                            message=(
                                "Multiple interface names resolve to the same Python identifier."
                            ),
                        )
                    )

                normalized_names.add(normalized_name)

                cls._check_interface(
                    file.path,
                    interface,
                    issues,
                )

    @classmethod
    def _check_interface(
        cls,
        path: str,
        interface: ProjectInterface,
        issues: list[ProjectPlanConsistencyIssue],
    ) -> None:
        name = interface.name

        parts = name.split(".")
        if len(parts) > 2 or any(
            not part.isidentifier() or keyword.iskeyword(part) for part in parts
        ):
            issues.append(
                ProjectPlanConsistencyIssue(
                    code=ConsistencyIssueCode.INVALID_INTERFACE_NAME,
                    path=path,
                    interface_name=name,
                    message=("Interface name must be a Python identifier or Class.method."),
                )
            )
            return

        try:
            declaration = cls.parse_named_signature(name, interface.signature)

        except (SyntaxError, ValueError, RecursionError):
            issues.append(
                ProjectPlanConsistencyIssue(
                    code=(ConsistencyIssueCode.INVALID_INTERFACE_SIGNATURE),
                    path=path,
                    interface_name=name,
                    message=(
                        "Signature must describe one valid Python function or class declaration."
                    ),
                )
            )
            return

        normalized_name = unicodedata.normalize(
            "NFKC",
            name,
        )

        if declaration.name != normalized_name.split(".")[-1]:
            issues.append(
                ProjectPlanConsistencyIssue(
                    code=ConsistencyIssueCode.INTERFACE_NAME_MISMATCH,
                    path=path,
                    interface_name=name,
                    message=(
                        f"Declared interface '{name}' does not "
                        f"match signature name '{declaration.name}'."
                    ),
                )
            )

    @classmethod
    def parse_named_signature(cls, name: str, signature: str):
        source = signature.strip()
        if "." in name:
            owner, method = name.split(".", 1)
            source = re.sub(
                r"(?m)^(\s*(?:(?:async\s+)?def\s+|async\s+)?)(" + re.escape(owner) + r"\.)",
                r"\1",
                source,
                count=1,
            )
            node = cls._parse_signature(source)
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                raise ValueError("Method signature must be a function declaration.")
            return node
        return cls._parse_signature(source)

    @staticmethod
    def _parse_signature(
        signature: str,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef:
        """Parse one interface declaration without executing it."""

        source = signature.strip()

        if not source:
            raise ValueError("Empty interface signature.")

        # Support abbreviated function signatures:
        # run(value: str) -> str
        if source.startswith("async ") and not source.startswith("async def "):
            source = "async def " + source[6:]
        if not source.startswith("@") and not re.match(
            r"^(?:async\s+def|def|class)\s+",
            source,
        ):
            source = f"def {source}"

        # Support declaration headers without a body.
        if source.endswith(":"):
            source += "\n    pass"

        try:
            tree = ast.parse(source)

        except SyntaxError:
            # Support headers without a trailing colon.
            source += ":\n    pass"
            tree = ast.parse(source)

        if len(tree.body) != 1:
            raise ValueError("Expected exactly one interface declaration.")

        declaration = tree.body[0]

        if not isinstance(
            declaration,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            raise ValueError("Unsupported interface declaration.")

        # compile() performs additional syntax checks that
        # ast.parse() alone does not perform, including
        # duplicate function arguments.
        #
        # The resulting code object is never executed.
        compile(
            tree,
            "<project-interface>",
            "exec",
            dont_inherit=True,
        )

        return declaration

    @staticmethod
    def _check_module_package_conflicts(
        project_plan: ProjectPlan,
        issues: list[ProjectPlanConsistencyIssue],
    ) -> None:
        paths = {file.path.casefold(): file.path for file in project_plan.files}

        for file in project_plan.files:
            path = PurePosixPath(file.path)

            if path.suffix != ".py":
                continue

            if path.name == "__init__.py":
                continue

            package_init = (path.with_suffix("") / "__init__.py").as_posix()

            conflicting_path = paths.get(package_init.casefold())

            if conflicting_path is None:
                continue

            issues.append(
                ProjectPlanConsistencyIssue(
                    code=(ConsistencyIssueCode.MODULE_PACKAGE_CONFLICT),
                    path=file.path,
                    message=(
                        f"Python module '{file.path}' conflicts "
                        f"with package '{conflicting_path}'. "
                        "Use distinct module and package names."
                    ),
                )
            )
