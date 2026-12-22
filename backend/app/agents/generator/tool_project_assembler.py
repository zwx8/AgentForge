from __future__ import annotations

import json

from backend.app.agents.generator.chat_client_template import (
    CHAT_CLIENT_TEMPLATE,
)
from backend.app.agents.generator.context import (
    GenerationContext,
)
from backend.app.agents.generator.service import (
    _validate_generated_files,
)
from backend.app.agents.generator.tool_agent_template import (
    TOOL_AGENT_TEMPLATE,
)
from backend.app.agents.generator.tool_config_template import (
    TOOL_CONFIG_TEMPLATE,
)
from backend.app.agents.generator.tool_runtime_generator import (
    ToolRuntimeGenerator,
)


class ToolAssemblyError(RuntimeError):
    """Raised when tool project assembly fails."""


TOOL_README_SECTION = """
## Tool Runtime

This project includes generated tool source code,
a tool registry, argument validation, execution policies,
and an OpenAI-compatible tool-calling loop.

Generated tool files are not automatically trusted.

- Tools are disabled by default.
- A trusted executor must be explicitly injected.
- Approval-required tools are not automatically exposed.
- Tool arguments are validated against their JSON schemas.
- Each task receives a fresh execution budget.
- Generated business code is not imported by the Agent.
- The model provider must support tool calling.

The default CLI can communicate with the model, but does
not execute untrusted generated tools.

Programmatic integration is available through:

    from agent import Agent
    from config import load_settings

    agent = Agent(
        load_settings(),
        executor=trusted_executor,
    )

The executor must be supplied by a trusted integration.
It is not included as an unrestricted local code executor.

Enabling a tool in the manifest does not establish that
its implementation is safe. Review, authorization and
isolated execution are required before activation.

Tool runtime assembly is provided by AgentForge
Generator v2.
""".strip()


class ToolProjectAssembler:
    """Assemble trusted runtime bindings.

    This assembler operates on source text only.
    It never imports or executes generated business code.
    """

    REQUIRED_BASE_FILES = frozenset(
        {
            "agent.py",
            "config.py",
            "main.py",
            "agent_spec.json",
            "requirements.txt",
            "README.md",
        }
    )

    REQUIRED_TOOL_FILES = frozenset(
        {
            "tools/__init__.py",
            "tools/manifest.json",
            "tool_runtime.py",
            "tool_loop.py",
        }
    )

    def assemble(
        self,
        context: GenerationContext,
        files: dict[str, str],
    ) -> dict[str, str]:
        if not context.tools:
            return dict(files)

        assembled = dict(files)

        required = self.REQUIRED_BASE_FILES | self.REQUIRED_TOOL_FILES

        required = required | {f"tools/{tool['name']}.py" for tool in context.tools}

        missing = required.difference(assembled)

        if missing:
            raise ToolAssemblyError("Missing required project files: " + ", ".join(sorted(missing)))

        if any(path.casefold() == "chat_client.py" for path in assembled):
            raise ToolAssemblyError("Reserved file conflict: chat_client.py")

        self._validate_manifest(
            context,
            assembled["tools/manifest.json"],
        )

        # Only trusted, deterministic templates may
        # replace these baseline project files.
        assembled["agent.py"] = TOOL_AGENT_TEMPLATE
        assembled["config.py"] = TOOL_CONFIG_TEMPLATE

        assembled["chat_client.py"] = CHAT_CLIENT_TEMPLATE

        assembled["requirements.txt"] = self._merge_requirements(assembled["requirements.txt"])

        assembled["README.md"] = (
            assembled["README.md"].rstrip() + "\n\n" + TOOL_README_SECTION + "\n"
        )

        try:
            validated = _validate_generated_files(assembled)
        except Exception as exc:
            raise ToolAssemblyError("Assembled project validation failed.") from exc

        total_size = sum(len(content.encode("utf-8")) for content in validated.values())

        if total_size > 5 * 1024 * 1024:
            raise ToolAssemblyError("Assembled project exceeds size limit.")

        return validated

    @staticmethod
    def _merge_requirements(
        existing: str,
    ) -> str:
        lines = existing.splitlines()

        dependencies = ToolRuntimeGenerator.REQUIRED_DEPENDENCIES

        for dependency in dependencies:
            if dependency not in {line.strip() for line in lines}:
                lines.append(dependency)

        return "\n".join(lines).rstrip() + "\n"

    @staticmethod
    def _validate_manifest(
        context: GenerationContext,
        content: str,
    ) -> None:
        try:
            manifest = json.loads(content)
        except (ValueError, TypeError) as exc:
            raise ToolAssemblyError("Invalid tool manifest JSON.") from exc

        if not isinstance(manifest, list):
            raise ToolAssemblyError("Tool manifest must be a list.")

        expected = {tool["name"]: tool for tool in context.tools}

        seen: set[str] = set()

        for item in manifest:
            if not isinstance(item, dict):
                raise ToolAssemblyError("Invalid manifest entry.")

            name = item.get("name")

            if not isinstance(name, str) or name not in expected or name in seen:
                raise ToolAssemblyError("Unexpected or duplicate tool.")

            seen.add(name)
            tool = expected[name]

            if item.get("module") != f"tools.{name}":
                raise ToolAssemblyError("Invalid tool module.")

            if item.get("entry_point") != "execute":
                raise ToolAssemblyError("Invalid tool entry point.")

            if item.get("description") != tool["description"]:
                raise ToolAssemblyError("Tool description mismatch.")

            if item.get("input_schema") != tool["input_schema"]:
                raise ToolAssemblyError("Tool schema mismatch.")

            if item.get("requires_approval") is not tool["requires_approval"]:
                raise ToolAssemblyError("Tool approval policy mismatch.")

            if item.get("generation_status") != "generated":
                raise ToolAssemblyError("Invalid tool generation status.")

            if item.get("execution_enabled") is not False:
                raise ToolAssemblyError("Generated tools must be disabled.")

        if seen != set(expected):
            raise ToolAssemblyError("Tool manifest is incomplete.")
