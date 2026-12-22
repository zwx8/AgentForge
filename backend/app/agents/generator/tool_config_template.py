from __future__ import annotations

TOOL_CONFIG_TEMPLATE = """from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True, slots=True)
class AgentSettings:
    name: str
    goal: str
    model: str
    base_url: str
    api_key: str
    temperature: float
    max_output_tokens: int
    timeout_seconds: int
    conversation_memory: bool
    max_steps: int
    max_tool_calls: int


def load_settings() -> AgentSettings:
    spec_path = PROJECT_ROOT / "agent_spec.json"

    with spec_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        spec = json.load(file)

    model_config = spec["model"]
    runtime_config = spec["runtime"]
    memory_config = spec["memory"]

    model = (
        os.getenv("AGENT_MODEL")
        or os.getenv("OPENAI_MODEL")
        or os.getenv("OLLAMA_MODEL")
        or os.getenv("AGENTFORGE_TARGET_MODEL_NAME")
        or model_config["model"]
    )

    base_url = (
        os.getenv("AGENT_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or os.getenv("OLLAMA_BASE_URL")
        or model_config.get("base_url")
        or "http://127.0.0.1:11434/v1"
    ).rstrip("/")

    return AgentSettings(
        name=spec["name"],
        goal=spec["goal"],
        model=model,
        base_url=base_url,
        api_key=os.getenv("AGENT_API_KEY", ""),
        temperature=model_config["temperature"],
        max_output_tokens=(
            model_config["max_output_tokens"]
        ),
        timeout_seconds=(
            runtime_config["timeout_seconds"]
        ),
        conversation_memory=(
            memory_config["conversation_memory"]
        ),
        max_steps=runtime_config["max_steps"],
        max_tool_calls=(
            runtime_config["max_tool_calls"]
        ),
    )
"""
