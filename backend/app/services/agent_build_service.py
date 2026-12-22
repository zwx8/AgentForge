from dataclasses import dataclass
from typing import Any

from backend.app.agents.generator.exporter import create_project_zip
from backend.app.agents.graph import build_agent_graph
from backend.app.agents.state import AgentBuildState
from backend.app.schemas.agent_spec import ModelConfig


class AgentBuildError(Exception):
    """Raised when an Agent project cannot be built."""


@dataclass(frozen=True, slots=True)
class AgentBuildResult:
    """Generated Agent project ready for delivery."""

    filename: str
    zip_content: bytes
    file_count: int


class AgentBuildService:
    """Coordinate the AgentForge development workflow."""

    def __init__(
        self,
        llm_client: Any,
        target_model: ModelConfig,
        *,
        max_revisions: int = 2,
    ) -> None:
        if llm_client is None:
            raise ValueError("Builder LLM client is required.")

        if not 0 <= max_revisions <= 5:
            raise ValueError("max_revisions must be between 0 and 5.")

        self._max_revisions = max_revisions

        self._graph = build_agent_graph(
            llm_client=llm_client,
            architect_llm_client=llm_client,
            target_model=target_model,
        )

    def build(self, request: str) -> AgentBuildResult:
        """Build and package an Agent from natural-language requirements."""

        if not isinstance(request, str) or not request.strip():
            raise AgentBuildError("Agent build request cannot be empty.")

        initial_state: AgentBuildState = {
            "request": request.strip(),
            "revision_count": 0,
            "max_revisions": self._max_revisions,
        }

        try:
            final_state = self._graph.invoke(
                initial_state,
                config={
                    "recursion_limit": 32,
                },
            )
        except Exception as exc:
            raise AgentBuildError("Agent development workflow failed.") from exc

        if final_state.get("review_passed") is not True:
            raise AgentBuildError("Agent design did not pass review.")

        if final_state.get("status") != "completed":
            raise AgentBuildError("Agent development workflow did not complete.")

        generated_files = final_state.get("generated_files")

        if not isinstance(generated_files, dict) or not generated_files:
            raise AgentBuildError("Agent development workflow produced no project files.")

        try:
            zip_content = create_project_zip(generated_files)
        except Exception as exc:
            raise AgentBuildError("Generated Agent project could not be exported.") from exc

        return AgentBuildResult(
            filename="agent-project.zip",
            zip_content=zip_content,
            file_count=len(generated_files),
        )
