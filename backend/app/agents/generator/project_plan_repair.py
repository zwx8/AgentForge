from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from backend.app.schemas.project_plan import (
    ProjectPlan, ProjectFilePlan, ProjectDependency, NonEmptyText,
    validate_project_path,
)


class ProjectPlanRepair(BaseModel):
    """Explicit changes to a structurally valid candidate plan."""
    model_config = ConfigDict(extra='forbid')
    replace_files: list[ProjectFilePlan] = Field(default_factory=list, max_length=50)
    add_files: list[ProjectFilePlan] = Field(default_factory=list, max_length=50)
    remove_files: list[str] = Field(default_factory=list, max_length=50)
    architecture_summary: NonEmptyText | None = None
    description: NonEmptyText | None = None
    entrypoint: str | None = None
    dependencies: list[ProjectDependency] | None = Field(default=None, max_length=30)
    acceptance_criteria: list[NonEmptyText] | None = Field(default=None, min_length=1, max_length=30)

    def merge_dict(self, base: ProjectPlan) -> dict[str, Any]:
        """Apply patch operations to a plan dict without final ProjectPlan validation.

        Callers that need post-merge cleanup (e.g. stripping forbidden approval
        artifacts) should use this, then validate. ``apply`` uses the same merge
        then validates immediately.
        """
        data = base.model_dump(mode='json')
        existing = {f.path: f for f in base.files}
        replace = {f.path: f for f in self.replace_files}
        add = {f.path: f for f in self.add_files}
        remove = set(self.remove_files)
        paths = [f.path for f in self.replace_files + self.add_files] + self.remove_files
        for path in paths:
            validate_project_path(path)
        if len(paths) != len({p.casefold() for p in paths}):
            raise ValueError('Duplicate or overlapping repair operations.')
        if not (set(replace) | remove) <= existing.keys():
            raise ValueError('Repair replacement/removal target does not exist.')
        if {p.casefold() for p in add} & {p.casefold() for p in existing}:
            raise ValueError('Repair addition already exists.')
        data['files'] = [
            replace.get(f.path, f).model_dump(mode='json')
            for f in base.files
            if f.path not in remove
        ]
        data['files'].extend(f.model_dump(mode='json') for f in self.add_files)

        # Removing a file must also drop inbound depends_on edges; otherwise
        # ProjectPlan validation fails with "Unknown file dependency" before
        # any downstream strip/normalize can heal the graph.
        removed_cf = {path.casefold() for path in remove}
        if removed_cf:
            for file in data['files']:
                depends = file.get('depends_on')
                if not isinstance(depends, list):
                    continue
                file['depends_on'] = [
                    item for item in depends if str(item).casefold() not in removed_cf
                ]

        for key in (
            'architecture_summary',
            'description',
            'entrypoint',
            'dependencies',
            'acceptance_criteria',
        ):
            value = getattr(self, key)
            if value is not None:
                data[key] = self.model_dump(mode='json')[key]
        return data

    def apply(self, base: ProjectPlan) -> ProjectPlan:
        data = self.merge_dict(base)
        result = ProjectPlan.model_validate(data)
        if result == base:
            raise ValueError('Repair must change the candidate plan.')
        return result
