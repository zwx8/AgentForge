from __future__ import annotations

from pathlib import PurePosixPath

from backend.app.schemas.project_plan import (
    ProjectFileKind,
    ProjectPlan,
)


class ProjectPlanQualityError(ValueError):
    """Raised when a project plan fails quality checks."""

    def __init__(self, issues: tuple[str, ...]) -> None:
        self.issues = issues

        super().__init__(
            "Project plan quality validation failed:\n"
            + "\n".join(f"- {issue}" for issue in issues)
        )


class ProjectPlanQualityValidator:
    """Validate generic standalone project requirements.

    This validator does not select application architectures,
    invent missing files, or implement business logic.
    """

    @classmethod
    def validate(
        cls,
        project_plan: ProjectPlan,
    ) -> None:
        issues = cls.collect_issues(project_plan)

        if issues:
            raise ProjectPlanQualityError(issues)

    @classmethod
    def collect_issues(
        cls,
        project_plan: ProjectPlan,
    ) -> tuple[str, ...]:
        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("Expected a ProjectPlan instance.")

        issues: list[str] = []

        cls._check_file_classification(
            project_plan,
            issues,
        )

        cls._check_project_completeness(
            project_plan,
            issues,
        )

        cls._check_test_dependencies(
            project_plan,
            issues,
        )

        return tuple(issues)

    @staticmethod
    def _check_file_classification(
        project_plan: ProjectPlan,
        issues: list[str],
    ) -> None:
        for file in project_plan.files:
            path = PurePosixPath(file.path)

            filename = path.name.lower()

            is_python_test = path.suffix.lower() == ".py" and (
                filename.startswith("test_") or filename.endswith("_test.py")
            )

            if is_python_test and file.kind != ProjectFileKind.TEST:
                issues.append(f"File '{file.path}' is a Python test file and must use kind 'test'.")

            if file.kind == ProjectFileKind.SOURCE and path.suffix.lower() == ".json":
                issues.append(
                    f"File '{file.path}' is JSON data, "
                    "not Python source code. "
                    "Use an appropriate file kind such "
                    "as 'config' or 'resource'."
                )

            if file.kind == ProjectFileKind.TEST and path.suffix.lower() != ".py":
                issues.append(f"Test file '{file.path}' must be a Python file.")

    @staticmethod
    def _check_project_completeness(
        project_plan: ProjectPlan,
        issues: list[str],
    ) -> None:
        if not project_plan.test_files:
            issues.append("The project must include automated Python test files with kind 'test'.")

        has_documentation = any(
            file.kind == ProjectFileKind.DOCUMENTATION for file in project_plan.files
        )

        if not has_documentation:
            issues.append(
                "The project must include installation "
                "and usage documentation with "
                "kind 'documentation'."
            )

        if project_plan.dependencies:
            has_dependency_file = any(
                file.kind == ProjectFileKind.DEPENDENCY for file in project_plan.files
            )

            if not has_dependency_file:
                issues.append(
                    "Third-party dependencies are declared, "
                    "but no dependency installation file "
                    "is planned. Include a suitable file "
                    "with kind 'dependency'."
                )

    @staticmethod
    def _check_test_dependencies(
        project_plan: ProjectPlan,
        issues: list[str],
    ) -> None:
        source_paths = {
            file.path
            for file in project_plan.files
            if file.kind == ProjectFileKind.SOURCE
            and PurePosixPath(file.path).suffix.lower() == ".py"
        }

        for file in project_plan.test_files:
            if not source_paths.intersection(file.depends_on):
                issues.append(
                    f"Test file '{file.path}' must declare "
                    "at least one Python source file "
                    "that it tests in depends_on."
                )

