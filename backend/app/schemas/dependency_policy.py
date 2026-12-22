"""Sandbox-safe third-party dependency policy for generated projects.

Docker Desktop wheel downloads cannot absorb local GPU/LLM stacks
(sentence-transformers → torch → CUDA). Prefer HTTP clients talking to the
configured local model endpoint (e.g. Ollama) instead.
"""

from __future__ import annotations

# Exact distribution names (PEP 503 normalized: lowercase, _ → -).
SANDBOX_FORBIDDEN_PACKAGES = frozenset(
    {
        "sentence-transformers",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "xformers",
        "peft",
        "diffusers",
        "torch",
        "torchvision",
        "torchaudio",
        "pytorch-lightning",
        "lightning",
        "tensorflow",
        "tensorflow-cpu",
        "tensorflow-gpu",
        "tf-keras",
        "keras",
        "jax",
        "jaxlib",
        "flax",
        "triton",
        "deepspeed",
        "vllm",
        "llama-cpp-python",
        "ctransformers",
        "openai-whisper",
        "whisper",
        "faiss-gpu",
    }
)

SANDBOX_FORBIDDEN_PREFIXES = (
    "nvidia-",
    "cuda-",
    "torch-",
)


def normalize_distribution_name(name: str) -> str:
    """Normalize a PyPI distribution name for policy checks."""
    return str(name or "").strip().casefold().replace("_", "-")


def sandbox_forbidden_package_reason(name: str) -> str | None:
    """Return a rejection reason when *name* is too heavy for the sandbox."""
    normalized = normalize_distribution_name(name)
    if not normalized:
        return None
    if normalized in SANDBOX_FORBIDDEN_PACKAGES or any(
        normalized.startswith(prefix) for prefix in SANDBOX_FORBIDDEN_PREFIXES
    ):
        return (
            f"Package {normalized!r} is forbidden in sandbox builds: it pulls "
            "multi-GB torch/CUDA wheels that exhaust Docker disk during pip "
            "download. For local RAG/embeddings/chat, call the configured "
            "Ollama/OpenAI-compatible HTTP endpoint with httpx (or similar) "
            "instead of embedding models in-process."
        )
    return None
