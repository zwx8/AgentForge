from __future__ import annotations

from copy import deepcopy

from backend.app.agents.generator.context import (
    GenerationContext,
)
from backend.app.agents.generator.orchestrator import (
    GenerationError,
    GeneratorOrchestrator,
)
from backend.app.agents.generator.tool_generator import (
    ToolCodeGenerator,
)
from backend.app.agents.generator.tool_loop_generator import (
    ToolLoopGenerator,
)
from backend.app.agents.generator.tool_runtime_generator import (
    ToolRuntimeGenerator,
)
from backend.app.llm.base import LLMClient


class ToolProjectGenerator:
    """Coordinate tool-specific target project generators.

    Generated business source remains untrusted.
    This class never imports or executes generated code.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        max_attempts: int = 2,
        max_output_tokens: int = 4096,
    ) -> None:
        self._generators = (
            ToolCodeGenerator(
                llm_client=llm_client,
                max_attempts=max_attempts,
                max_output_tokens=max_output_tokens,
            ),
            ToolRuntimeGenerator(),
            ToolLoopGenerator(),
        )

    def generate(
        self,
        context: GenerationContext,
    ) -> dict[str, str]:
        if not context.tools:
            return {}

        files: dict[str, str] = {}

        for generator in self._generators:
            try:
                generated_files = generator.generate(deepcopy(context))

                if not isinstance(generated_files, dict):
                    raise TypeError("Generator must return a file dictionary.")

                GeneratorOrchestrator._merge_files(
                    files,
                    generated_files,
                )

            except Exception as exc:
                raise GenerationError(
                    f"Tool project component generation failed: {type(generator).__name__}"
                ) from exc

        required_files = {
            "tools/__init__.py",
            "tools/manifest.json",
            "tool_runtime.py",
            "tool_loop.py",
        }

        required_files.update(f"tools/{tool['name']}.py" for tool in context.tools)

        missing = required_files.difference(files)

        if missing:
            raise GenerationError(
                "Tool project is missing required files: " + ", ".join(sorted(missing))
            )

        return files
