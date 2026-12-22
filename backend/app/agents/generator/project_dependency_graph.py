from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from backend.app.schemas.project_plan import (
    ProjectFilePlan,
    ProjectPlan,
)


class ProjectDependencyError(ValueError):
    """Raised when a project dependency graph is invalid."""


class CircularDependencyError(ProjectDependencyError):
    """Raised when planned files contain a dependency cycle."""

    def __init__(
        self,
        cycle: tuple[str, ...],
    ) -> None:
        self.cycle = cycle

        super().__init__("Circular file dependency detected: " + " -> ".join(cycle))


@dataclass(frozen=True, slots=True)
class GenerationBatch:
    """A group of files whose dependencies are ready."""

    index: int
    files: tuple[str, ...]

    @property
    def file_count(self) -> int:
        return len(self.files)


class ProjectDependencyGraph:
    """Analyze dependencies declared by an autonomous project plan.

    This class does not assume any predefined Agent architecture
    or business application type.
    """

    def __init__(
        self,
        project_plan: ProjectPlan,
    ) -> None:
        if not isinstance(project_plan, ProjectPlan):
            raise TypeError("project_plan must be a ProjectPlan.")

        # Revalidate and snapshot the supplied plan.
        # Pydantic models may have been mutated after creation.
        self._plan = ProjectPlan.model_validate(project_plan.model_dump(mode="python"))

        self._files: dict[str, ProjectFilePlan] = {file.path: file for file in self._plan.files}

        self._dependencies: dict[str, tuple[str, ...]] = {
            file.path: tuple(file.depends_on) for file in self._plan.files
        }

        self._dependents: dict[str, list[str]] = {path: [] for path in self._files}

        for path, dependencies in self._dependencies.items():
            for dependency in dependencies:
                self._dependents[dependency].append(path)

        cycle = self._find_cycle()

        if cycle:
            raise CircularDependencyError(cycle)

        self._batches = self._build_batches()

        self._generation_order = tuple(path for batch in self._batches for path in batch.files)

    @property
    def file_count(self) -> int:
        return len(self._files)

    @property
    def edge_count(self) -> int:
        return sum(len(dependencies) for dependencies in self._dependencies.values())

    @property
    def file_paths(self) -> tuple[str, ...]:
        return tuple(self._files)

    @property
    def generation_order(self) -> tuple[str, ...]:
        """Return a deterministic topological file order."""

        return self._generation_order

    @property
    def generation_batches(self) -> tuple[GenerationBatch, ...]:
        return self._batches

    @property
    def root_files(self) -> tuple[str, ...]:
        """Return files that have no declared dependencies."""

        return tuple(path for path, dependencies in self._dependencies.items() if not dependencies)

    @property
    def leaf_files(self) -> tuple[str, ...]:
        """Return files not depended upon by other files."""

        return tuple(path for path, dependents in self._dependents.items() if not dependents)

    def get_file(
        self,
        path: str,
    ) -> ProjectFilePlan:
        self._require_file(path)

        return self._files[path].model_copy(deep=True)

    def direct_dependencies(
        self,
        path: str,
    ) -> tuple[str, ...]:
        self._require_file(path)

        return self._dependencies[path]

    def direct_dependents(
        self,
        path: str,
    ) -> tuple[str, ...]:
        self._require_file(path)

        return tuple(self._dependents[path])

    def transitive_dependencies(
        self,
        path: str,
    ) -> tuple[str, ...]:
        """Return all prerequisites in generation order."""

        self._require_file(path)

        visited = self._collect_reachable(
            self._dependencies[path],
            self._dependencies,
        )

        return tuple(candidate for candidate in self._generation_order if candidate in visited)

    def transitive_dependents(
        self,
        path: str,
    ) -> tuple[str, ...]:
        """Return all downstream files affected by a change."""

        self._require_file(path)

        adjacency = {name: tuple(dependents) for name, dependents in self._dependents.items()}

        visited = self._collect_reachable(
            adjacency[path],
            adjacency,
        )

        return tuple(candidate for candidate in self._generation_order if candidate in visited)

    def generation_tasks(
        self,
    ) -> tuple[ProjectFilePlan, ...]:
        """Return independent copies of ordered file plans."""

        return tuple(self.get_file(path) for path in self._generation_order)

    def _require_file(
        self,
        path: str,
    ) -> None:
        if not isinstance(path, str):
            raise TypeError("File path must be a string.")

        if path not in self._files:
            raise ProjectDependencyError(f"Unknown project file: {path}")

    @staticmethod
    def _collect_reachable(
        starting_paths: tuple[str, ...],
        adjacency: dict[str, tuple[str, ...]],
    ) -> set[str]:
        visited: set[str] = set()

        queue = deque(starting_paths)

        while queue:
            current = queue.popleft()

            if current in visited:
                continue

            visited.add(current)

            queue.extend(adjacency[current])

        return visited

    def _find_cycle(
        self,
    ) -> tuple[str, ...] | None:
        """Find one concrete cycle using depth-first search."""

        unvisited = 0
        visiting = 1
        visited = 2

        states = {path: unvisited for path in self._files}

        stack: list[str] = []

        def visit(
            path: str,
        ) -> tuple[str, ...] | None:
            states[path] = visiting
            stack.append(path)

            for dependency in self._dependencies[path]:
                state = states[dependency]

                if state == visiting:
                    start = stack.index(dependency)

                    return tuple(stack[start:] + [dependency])

                if state == unvisited:
                    cycle = visit(dependency)

                    if cycle:
                        return cycle

            stack.pop()
            states[path] = visited

            return None

        for path in self._files:
            if states[path] == unvisited:
                cycle = visit(path)

                if cycle:
                    return cycle

        return None

    def _build_batches(
        self,
    ) -> tuple[GenerationBatch, ...]:
        """Build topological layers using Kahn's algorithm."""

        remaining_dependencies = {
            path: len(dependencies) for path, dependencies in self._dependencies.items()
        }

        ready = [path for path in self._files if remaining_dependencies[path] == 0]

        batches: list[GenerationBatch] = []

        processed = 0

        while ready:
            batch_files = tuple(ready)

            batches.append(
                GenerationBatch(
                    index=len(batches) + 1,
                    files=batch_files,
                )
            )

            processed += len(batch_files)

            next_ready: set[str] = set()

            for path in batch_files:
                for dependent in self._dependents[path]:
                    remaining_dependencies[dependent] -= 1

                    if remaining_dependencies[dependent] == 0:
                        next_ready.add(dependent)

            # Preserve the original plan order for files
            # belonging to the same generation batch.
            ready = [path for path in self._files if path in next_ready]

        if processed != len(self._files):
            raise ProjectDependencyError("Unable to resolve project generation order.")

        return tuple(batches)
