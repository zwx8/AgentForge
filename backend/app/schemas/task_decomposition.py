from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.schemas.project_plan import (
    NonEmptyText,
    ProjectFileKind,
    ProjectPlan,
    validate_project_path,
)

MAX_DECOMPOSED_FILES = 5


class TaskDecomposition(BaseModel):
    """Proposed file-level decomposition, not an authorized plan change."""

    model_config = ConfigDict(extra="forbid")

    target_path: str
    rationale: NonEmptyText
    subtask_paths: list[str] = Field(min_length=1, max_length=MAX_DECOMPOSED_FILES)
    revised_plan: ProjectPlan

    @field_validator("target_path")
    @classmethod
    def validate_target(cls, value: str) -> str:
        return validate_project_path(value)

    @field_validator("subtask_paths")
    @classmethod
    def validate_subtasks(cls, values: list[str]) -> list[str]:
        paths = [validate_project_path(value) for value in values]
        if len({path.casefold() for path in paths}) != len(paths):
            raise ValueError("Duplicate subtask paths.")
        return paths

    @model_validator(mode="after")
    def validate_structure(self) -> Self:
        files = {file.path: file for file in self.revised_plan.files}
        if self.target_path not in files:
            raise ValueError("Target file must remain in the revised plan.")
        if self.target_path.casefold() in {path.casefold() for path in self.subtask_paths}:
            raise ValueError("Target file cannot be a subtask.")
        for path in [self.target_path, *self.subtask_paths]:
            file = files.get(path)
            if file is None:
                raise ValueError(f"Decomposition file is missing: {path}")
            if file.kind != ProjectFileKind.SOURCE or not path.endswith(".py"):
                raise ValueError(f"Decomposition file must be Python source: {path}")
        # Every subtask must be reachable through the target's dependency graph.
        # The visited set bounds traversal even if the proposed graph is cyclic.
        reachable: set[str] = set()
        pending = list(files[self.target_path].depends_on)
        while pending:
            path = pending.pop()
            if path not in reachable:
                reachable.add(path)
                pending.extend(files[path].depends_on)
        if not set(self.subtask_paths).issubset(reachable):
            raise ValueError("Every subtask must be a dependency of the target.")
        return self
