from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from backend.app.schemas.dependency_policy import sandbox_forbidden_package_reason

MAX_PROJECT_FILES = 50
MAX_PROJECT_DEPENDENCIES = 30
MAX_PATH_LENGTH = 240


NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=4000,
    ),
]


WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


FORBIDDEN_DIRECTORIES = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
    }
)


def validate_project_path(value: str) -> str:
    """Validate a portable relative project path."""

    if not isinstance(value, str):
        raise ValueError("Project path must be a string.")

    if not value or len(value) > MAX_PATH_LENGTH:
        raise ValueError("Invalid project path length.")

    if value != value.strip():
        raise ValueError("Project path cannot contain surrounding whitespace.")

    if "\\" in value:
        raise ValueError("Project paths must use forward slashes.")

    if any(character in value for character in '<>:"|?*'):
        raise ValueError("Project path contains forbidden characters.")

    if any(ord(character) < 32 for character in value):
        raise ValueError("Project path contains control characters.")

    path = PurePosixPath(value)

    if path.is_absolute():
        raise ValueError("Absolute project paths are forbidden.")

    parts = value.split("/")

    for part in parts:
        if part in {"", ".", ".."}:
            raise ValueError("Non-canonical project path.")

        if part.endswith((" ", ".")):
            raise ValueError("Invalid Windows path component.")

        if part.casefold() in FORBIDDEN_DIRECTORIES:
            raise ValueError("Forbidden project directory.")

        stem = part.split(".", 1)[0].upper()

        if stem in WINDOWS_RESERVED_NAMES:
            raise ValueError("Reserved Windows path component.")

    return value


class ProjectFileKind(StrEnum):
    """Generic engineering file categories.

    These categories describe engineering responsibilities,
    not predefined Agent application capabilities.
    """

    SOURCE = "source"
    TEST = "test"
    CONFIG = "config"
    DOCUMENTATION = "documentation"
    DEPENDENCY = "dependency"
    RESOURCE = "resource"
    OTHER = "other"


class ProjectInterface(BaseModel):
    """A public interface planned for a generated file."""

    model_config = ConfigDict(
        extra="forbid",
    )

    name: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=200,
        ),
    ]

    signature: NonEmptyText

    description: NonEmptyText


class ProjectFilePlan(BaseModel):
    """Implementation plan for one project file."""

    model_config = ConfigDict(
        extra="forbid",
    )

    path: str

    kind: ProjectFileKind

    purpose: NonEmptyText

    implementation_requirements: list[NonEmptyText] = Field(
        min_length=1,
        max_length=30,
    )

    interfaces: list[ProjectInterface] = Field(
        default_factory=list,
        max_length=30,
    )

    depends_on: list[str] = Field(
        default_factory=list,
        max_length=MAX_PROJECT_FILES,
    )

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return validate_project_path(value)

    @field_validator("depends_on")
    @classmethod
    def validate_dependencies(
        cls,
        values: list[str],
    ) -> list[str]:
        validated = [validate_project_path(value) for value in values]

        normalized = [value.casefold() for value in validated]

        if len(normalized) != len(set(normalized)):
            raise ValueError("Duplicate file dependencies.")

        return validated

    @model_validator(mode="after")
    def validate_file(self) -> Self:
        if self.path.casefold() in {dependency.casefold() for dependency in self.depends_on}:
            raise ValueError("A file cannot depend on itself.")

        names = [interface.name for interface in self.interfaces]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate interface names.")

        return self


class ProjectDependency(BaseModel):
    """A proposed third-party Python dependency."""

    model_config = ConfigDict(
        extra="forbid",
    )

    name: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=100,
            pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        ),
    ]

    version_constraint: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            max_length=100,
        ),
    ] = ""

    purpose: NonEmptyText

    @field_validator("name")
    @classmethod
    def validate_package_name(cls, value: str) -> str:
        reason = sandbox_forbidden_package_reason(value)
        if reason:
            raise ValueError(reason)
        return value

    @field_validator("version_constraint")
    @classmethod
    def validate_version_constraint(
        cls,
        value: str,
    ) -> str:
        if not value:
            return value

        pattern = (
            r"(?:===|==|!=|~=|>=|<=|>|<)"
            r"[A-Za-z0-9.*+!_-]+"
        )

        parts = value.split(",")

        if not all(re.fullmatch(pattern, part.strip()) for part in parts):
            raise ValueError("Invalid dependency version constraint.")

        return ",".join(part.strip() for part in parts)


class ProjectPlan(BaseModel):
    """Model-generated engineering plan.

    The plan describes what should be implemented.
    It does not contain executable source code.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    schema_version: str = "1.0"

    project_name: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=80,
            pattern=r"^[a-z][a-z0-9_]*$",
        ),
    ]

    description: NonEmptyText

    architecture_summary: NonEmptyText

    entrypoint: str

    files: list[ProjectFilePlan] = Field(
        min_length=1,
        max_length=MAX_PROJECT_FILES,
    )

    dependencies: list[ProjectDependency] = Field(
        default_factory=list,
        max_length=MAX_PROJECT_DEPENDENCIES,
    )

    acceptance_criteria: list[NonEmptyText] = Field(
        min_length=1,
        max_length=30,
    )

    @field_validator("schema_version")
    @classmethod
    def validate_schema_version(
        cls,
        value: str,
    ) -> str:
        if value != "1.0":
            raise ValueError("Unsupported project plan schema version.")

        return value

    @field_validator("entrypoint")
    @classmethod
    def validate_entrypoint(
        cls,
        value: str,
    ) -> str:
        return validate_project_path(value)

    @model_validator(mode="after")
    def validate_project(self) -> Self:
        file_map: dict[str, ProjectFilePlan] = {}

        for file in self.files:
            normalized = file.path.casefold()

            if normalized in file_map:
                raise ValueError(f"Duplicate project file: {file.path}")

            file_map[normalized] = file

        # Prevent file/directory conflicts.
        for file in self.files:
            parts = file.path.casefold().split("/")

            for index in range(1, len(parts)):
                parent = "/".join(parts[:index])

                if parent in file_map:
                    raise ValueError(f"File/directory conflict: {file.path}")

        entrypoint = file_map.get(self.entrypoint.casefold())

        if entrypoint is None:
            raise ValueError("Entrypoint is not a planned file.")

        if entrypoint.path != self.entrypoint:
            raise ValueError("Entrypoint path casing mismatch.")

        if entrypoint.kind != ProjectFileKind.SOURCE or not entrypoint.path.endswith(".py"):
            raise ValueError("Entrypoint must be a Python source file.")

        # Every declared file dependency must exist.
        for file in self.files:
            for dependency in file.depends_on:
                target = file_map.get(dependency.casefold())

                if target is None:
                    raise ValueError(f"Unknown file dependency: {file.path} -> {dependency}")

                if target.path != dependency:
                    raise ValueError(f"Dependency path casing mismatch: {dependency}")

        # Normalize package names using the standard
        # Python package-name normalization convention.
        dependency_names: set[str] = set()

        for dependency in self.dependencies:
            normalized = re.sub(
                r"[-_.]+",
                "-",
                dependency.name,
            ).lower()

            if normalized in dependency_names:
                raise ValueError(f"Duplicate project dependency: {dependency.name}")

            dependency_names.add(normalized)

        return self

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def source_files(self) -> list[ProjectFilePlan]:
        return [file for file in self.files if file.kind == ProjectFileKind.SOURCE]

    @property
    def test_files(self) -> list[ProjectFilePlan]:
        return [file for file in self.files if file.kind == ProjectFileKind.TEST]
