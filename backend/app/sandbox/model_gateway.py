"""Bounded model gateway; never accepts an upstream URL from the sandbox.

Supports Ollama native chat/embeddings and OpenAI-compatible chat/embeddings so
generated agents can speak either protocol during acceptance. With
``mock_responses=True``, chat and embeddings are deterministic fakes — no live
Ollama weights required for KB load/ask gates.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
from time import monotonic, time

MAX_REQUEST = 256 * 1024
MAX_RESPONSE = 512 * 1024
MAX_FRAME = 2 * 1024 * 1024
_UPSTREAM_LOCK = threading.Lock()
# 64 dims: Chinese bigram bags collide too often at 32 (b486e_cjk_embed).
MOCK_EMBEDDING_DIMS = 64

ALLOWED_ROUTES = {
    ("GET", "/api/tags"),
    ("POST", "/api/chat"),
    ("POST", "/api/embeddings"),
    ("POST", "/api/embed"),
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/embeddings"),
}


def get_gateway_model() -> str:
    """Trusted acceptance chat model name from settings/env."""
    try:
        from backend.app.core.config import get_settings

        name = get_settings().target_model_name.strip()
        if name:
            return name
    except Exception:
        pass
    return os.getenv("AGENTFORGE_TARGET_MODEL_NAME", "qwen3:4b-instruct").strip() or "qwen3:4b-instruct"


def get_gateway_embedding_model() -> str:
    """Trusted acceptance embedding model label (mock or upstream name)."""
    try:
        from backend.app.core.config import get_settings

        name = get_settings().target_embedding_model_name.strip()
        if name:
            return name
    except Exception:
        pass
    for key in (
        "AGENTFORGE_TARGET_EMBEDDING_MODEL_NAME",
        "AGENTFORGE_TARGET_EMBEDDING_MODEL",
    ):
        env = os.getenv(key, "").strip()
        if env:
            return env
    return "nomic-embed-text"


# Backward-compatible default for imports/tests; live validation uses get_gateway_model().
MODEL = "qwen3:4b-instruct"


def strict_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("Duplicate key")
            result[k] = v
        return result

    def invalid(value):
        raise ValueError("Nonfinite number")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def _validate_messages(messages):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise ValueError("Invalid messages")
    normalized = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Invalid message")
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("Invalid message")
        if not isinstance(content, str):
            raise ValueError("Invalid message")
        # Drop unsupported OpenAI-only keys; keep a strict role/content pair for upstream.
        normalized.append({"role": role, "content": content})
    return normalized


def validate_chat(body, *, model: str | None = None):
    allowed_model = model or get_gateway_model()
    if not isinstance(body, dict) or set(body) - {"model", "messages", "stream", "format", "options", "think"}:
        raise ValueError("Unsupported chat fields")
    if body.get("model") != allowed_model or body.get("stream", False) is not False:
        raise ValueError("Model or streaming not allowed")
    messages = _validate_messages(body.get("messages"))
    options = body.get("options", {})
    if not isinstance(options, dict) or set(options) - {"temperature", "num_predict", "num_ctx"}:
        raise ValueError("Unsupported options")
    for key, maximum in [("num_predict", 2048), ("num_ctx", 16384)]:
        value = options.get(key, maximum)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("Invalid token limit")
    temp = options.get("temperature", 0.2)
    if type(temp) not in (int, float) or not 0 <= temp <= 2:
        raise ValueError("Invalid temperature")
    if body.get("format", "") not in ("", "json") or type(body.get("think", False)) is not bool:
        raise ValueError("Unsupported format")
    return {
        **body,
        "model": allowed_model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "num_ctx": 16384,
            "num_predict": 2048,
            "temperature": 0.2,
            **options,
        },
    }


def validate_openai_chat(body, *, model: str | None = None):
    """Validate OpenAI chat.completions and map to the trusted Ollama chat payload."""
    allowed_model = model or get_gateway_model()
    if not isinstance(body, dict):
        raise ValueError("Unsupported chat fields")
    allowed = {
        "model",
        "messages",
        "stream",
        "temperature",
        "max_tokens",
        "max_completion_tokens",
        "top_p",
        "n",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "user",
        "response_format",
        "tools",
        "tool_choice",
    }
    if set(body) - allowed:
        raise ValueError("Unsupported chat fields")
    if body.get("model") != allowed_model or body.get("stream", False) is not False:
        raise ValueError("Model or streaming not allowed")
    if body.get("n", 1) not in (None, 1):
        raise ValueError("Only n=1 is supported")
    messages = _validate_messages(body.get("messages"))
    # Ignore tools for upstream validation: acceptance agents may advertise tools,
    # but the trusted gateway only executes plain chat completions.
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens", 2048))
    if max_tokens is None:
        max_tokens = 2048
    if type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
        raise ValueError("Invalid token limit")
    temp = body.get("temperature", 0.2)
    if temp is None:
        temp = 0.2
    if type(temp) not in (int, float) or not 0 <= temp <= 2:
        raise ValueError("Invalid temperature")
    response_format = body.get("response_format")
    fmt = ""
    if response_format is not None:
        if not isinstance(response_format, dict) or response_format.get("type") not in {"text", "json_object"}:
            raise ValueError("Unsupported format")
        if response_format.get("type") == "json_object":
            fmt = "json"
    return {
        "model": allowed_model,
        "messages": messages,
        "stream": False,
        "think": False,
        "format": fmt,
        "options": {
            "num_ctx": 16384,
            "num_predict": max_tokens,
            "temperature": float(temp),
        },
    }


def openai_chat_response(*, model: str, content: str) -> dict:
    return {
        "id": "chatcmpl-agentforge",
        "object": "chat.completion",
        "created": int(time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


# Function words that would otherwise glue unrelated asks to any fixture.
# Latin stopwords cover English space-tokenized bags (888a5a8); CJK singles
# cover Chinese function words after bigram tokenization (b486e_cjk_embed).
_MOCK_EMBED_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "of",
        "and",
        "or",
        "to",
        "in",
        "on",
        "for",
        "with",
        "it",
        "this",
        "that",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "when",
        "where",
        "why",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "just",
        "about",
        "的",
        "是",
        "了",
        "在",
        "有",
        "和",
        "与",
        "或",
        "吗",
        "呢",
        "吧",
        "谁",
        "什么",
        "多少",
        "如何",
        "怎么",
        "到",
        "为",
        "也",
        "都",
        "就",
        "而",
        "被",
        "把",
        "让",
        "从",
        "对",
        "于",
        "及",
        "等",
        "一个",
        "一种",
    }
)

# Latin/digit runs stay whole words; CJK runs must NOT glue to Latin (b486e).
_MOCK_TOKEN_PIECE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")


def _mock_tokenize(text: str) -> list[str]:
    """Split mixed Latin/CJK text into embedding / overlap tokens.

    Latin and digits are word-level. Continuous Han is emitted as bigrams
    (single-character runs stay unigrams) so ``Python是谁发明的`` shares
    ``python`` / ``发明`` with a Chinese fixture instead of hashing as one
    glued blob that never overlaps (b486e_cjk_embed).
    """
    seed = text if isinstance(text, str) else ""
    tokens: list[str] = []
    for match in _MOCK_TOKEN_PIECE.finditer(seed.casefold()):
        piece = match.group(0)
        if not piece:
            continue
        if piece.isascii():
            tokens.append(piece)
            continue
        if len(piece) == 1:
            tokens.append(piece)
        else:
            tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
    return tokens


def build_mock_embedding(
    text: str,
    *,
    dims: int = MOCK_EMBEDDING_DIMS,
) -> list[float]:
    """Deterministic pseudo-embedding from text (same input → same vector).

    Used by acceptance mocks so KB indexing/retrieval can run without a real
    embedding model. Content-token bag-of-features (4165b87/888a5a8/b486e):
    shared non-stopword tokens raise cosine so matching asks clear a modest
    RELEVANCE_THRESHOLD, while unrelated asks stay near-orthogonal and can
    still refuse. Whole-string SHA256 vectors were near-orthogonal for related
    text; unsigned stopword-heavy bags made unrelated asks look relevant;
    Latin+CJK glued runs made Chinese matching asks look orthogonal.
    """
    if type(dims) is not int or not 8 <= dims <= 256:
        raise ValueError("Invalid embedding dims")
    seed = text if isinstance(text, str) else ""
    values = [0.0] * dims
    tokens = [token for token in _mock_tokenize(seed) if token not in _MOCK_EMBED_STOPWORDS]
    if not tokens:
        tokens = ["_empty"]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dims
        values[idx] += 1.0
    # Tiny full-string salt — keeps identical bags distinguishable without
    # erasing the overlap signal used by relevance thresholds.
    salt = hashlib.sha256(seed.encode("utf-8")).digest()
    salt_idx = int.from_bytes(salt[:4], "big") % dims
    values[salt_idx] += 0.05
    norm = sum(v * v for v in values) ** 0.5
    if norm <= 0:
        return values
    return [v / norm for v in values]


def validate_ollama_embedding(body: dict) -> list[str]:
    """Return prompt/input text(s) from an Ollama embeddings request body."""
    if not isinstance(body, dict):
        raise ValueError("Invalid embedding body")
    # /api/embeddings uses prompt; /api/embed uses input (str or list).
    if "prompt" in body:
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Invalid embedding prompt")
        if len(prompt.encode("utf-8")) > MAX_REQUEST:
            raise ValueError("Oversized embedding prompt")
        return [prompt]
    raw_input = body.get("input")
    if isinstance(raw_input, str) and raw_input.strip():
        if len(raw_input.encode("utf-8")) > MAX_REQUEST:
            raise ValueError("Oversized embedding input")
        return [raw_input]
    if isinstance(raw_input, list) and raw_input:
        texts: list[str] = []
        for item in raw_input[:32]:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Invalid embedding input")
            if len(item.encode("utf-8")) > MAX_REQUEST:
                raise ValueError("Oversized embedding input")
            texts.append(item)
        return texts
    raise ValueError("Invalid embedding body")


def validate_openai_embedding(body: dict) -> list[str]:
    """Return one or more input strings from an OpenAI embeddings body."""
    if not isinstance(body, dict):
        raise ValueError("Invalid embedding body")
    allowed = {"model", "input", "encoding_format", "dimensions", "user"}
    if set(body) - allowed:
        raise ValueError("Unsupported embedding fields")
    raw_input = body.get("input")
    if isinstance(raw_input, str) and raw_input.strip():
        texts = [raw_input]
    elif isinstance(raw_input, list) and raw_input:
        texts = []
        for item in raw_input[:32]:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Invalid embedding input")
            texts.append(item)
    else:
        raise ValueError("Invalid embedding input")
    for text in texts:
        if len(text.encode("utf-8")) > MAX_REQUEST:
            raise ValueError("Oversized embedding input")
    return texts


def openai_embedding_response(*, model: str, vectors: list[list[float]]) -> dict:
    return {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "embedding": vector,
                "index": index,
            }
            for index, vector in enumerate(vectors)
        ],
        "model": model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


_MOCK_REFUSAL_PHRASE = "无法回答：知识库中未找到相关信息。"

_MOCK_CITATION_LEAF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[(?:Source|来源)\s*[:：]\s*([^\]\n]{1,120})\]", re.IGNORECASE),
    re.compile(
        r"(?:^|\n)\s*(?:Source|来源|source_path|source_file)\s*[:：]\s*([^\n\]]{1,120})",
        re.IGNORECASE | re.MULTILINE,
    ),
)

_MOCK_DOC_LEAF_RE = re.compile(
    r"\b([A-Za-z0-9._-]+\.(?:txt|md|markdown|pdf))\b",
    re.IGNORECASE,
)

# Instruction placeholders like [来源: <source_name>] / [来源: path] must not
# become citation leaves — only real document names from retrieved context.
_MOCK_LEAF_PLACEHOLDERS = frozenset(
    {
        "path",
        "leaf",
        "source",
        "source_name",
        "source_path",
        "source_file",
        "filename",
        "file",
        "filepath",
        "file_path",
        "doc",
        "document",
        "name",
        "basename",
        "<source_name>",
        "<path>",
        "<leaf>",
        "<source>",
        "<file>",
        "<filename>",
    }
)

_MOCK_RAG_MARKERS = (
    "知识库",
    "citation",
    "来源",
    "[source",
    "retrieved",
    "context",
    "无法回答",
    "cannot answer",
    "fixture",
    "vector store",
    "rag",
)


def _mock_document_leaf(raw: str) -> str | None:
    text = (raw or "").strip().strip("'\"")
    if not text:
        return None
    # Prefer a real document leaf when the path is nested.
    match = _MOCK_DOC_LEAF_RE.search(text.replace("\\", "/"))
    if match:
        leaf = match.group(1)
        if leaf.casefold() not in _MOCK_LEAF_PLACEHOLDERS:
            return leaf
        return None
    leaf = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip()
    if not leaf:
        return None
    # Drop angle-bracket templates and generic instruction tokens.
    if "<" in leaf or ">" in leaf:
        return None
    if leaf.casefold() in _MOCK_LEAF_PLACEHOLDERS:
        return None
    # Bare tokens without a document extension are usually prompt instructions
    # ("path", "leaf"), not retrieved fixtures — ignore them.
    if not _MOCK_DOC_LEAF_RE.fullmatch(leaf):
        return None
    return leaf


def _mock_context_source_leaves(messages: list[dict]) -> list[str]:
    """Source leaves from system/tool context — never from the bare user question."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(candidate: str | None) -> None:
        if not candidate:
            return
        key = candidate.casefold()
        if key in seen:
            return
        seen.add(key)
        found.append(candidate)

    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user":
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        # Prefer real filenames first so instruction templates cannot win leaves[0].
        for hit in _MOCK_DOC_LEAF_RE.findall(content):
            _add(_mock_document_leaf(hit))
        for pattern in _MOCK_CITATION_LEAF_PATTERNS:
            for hit in pattern.findall(content):
                _add(_mock_document_leaf(hit if isinstance(hit, str) else str(hit)))
    return found


def _mock_looks_like_rag(blob: str) -> bool:
    low = blob.casefold()
    return any(marker in low for marker in _MOCK_RAG_MARKERS)


def _mock_content_tokens(text: str) -> set[str]:
    """Non-stopword tokens used for mock RAG relevance (same bag as embeddings)."""
    return {
        token
        for token in _mock_tokenize(text or "")
        if token not in _MOCK_EMBED_STOPWORDS and len(token) > 1
    }


def _mock_question_overlaps_context(messages: list[dict], *, question: str) -> bool:
    """True when the user question shares content tokens with non-user context.

    Guards against agents that still call chat after a weak/wrong retrieval: an
    unrelated ask must refuse even if a source leaf is present in the prompt.
    """
    q_tokens = _mock_content_tokens(question)
    if not q_tokens:
        return False
    context_bits: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") == "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            context_bits.append(content)
    ctx_tokens = _mock_content_tokens("\n".join(context_bits))
    # Filename leaves alone (sample/txt) must not count as topical overlap.
    for leaf in _mock_context_source_leaves(messages):
        ctx_tokens -= _mock_content_tokens(leaf)
        ctx_tokens -= _mock_content_tokens(leaf.rsplit(".", 1)[0])
    return bool(q_tokens & ctx_tokens)


def _mock_citation_markers(leaf: str, *, blob: str) -> list[str]:
    """Emit citation forms that KB-QA acceptance oracles accept.

    Always include both ``[来源:]`` and ``[Source:]`` so frozen plans that pick
    either language still pass against the mock (c8d1). ``blob`` is retained for
    call-site compatibility / future ordering hints.
    """
    _ = blob
    markers = [f"[来源: {leaf}]", f"[Source: {leaf}]"]
    out: list[str] = []
    seen: set[str] = set()
    for item in markers:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def build_mock_chat_content(
    messages: list[dict],
    *,
    want_json: bool = False,
) -> str:
    """Deterministic mock reply for acceptance runs.

    Non-RAG briefs still echo stable ids / user text. KB-QA prompts that already
    carry retrieved source leaves also get citation markers so frozen
    ``[来源:]`` / ``[Source:]`` oracles can pass without a live model. RAG
    prompts with no source context return an explicit refusal phrase.
    """
    texts: list[str] = []
    last_user = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        role = message.get("role")
        texts.append(content)
        if role == "user":
            last_user = content
    blob = "\n".join(texts)
    ids = re.findall(r"\b[A-Z]{1,8}\d{2,8}\b", blob)
    quoted = re.findall(r"[\"']([^\"'\n]{1,64})[\"']", blob)
    prefer_json = want_json or ("json" in blob.casefold() and "{" in blob)
    if prefer_json:
        payload: dict[str, object] = {"ok": True, "source": "agentforge-mock"}
        if ids:
            payload["id"] = ids[0]
            payload["ticket_id"] = ids[0]
        if quoted:
            payload["text"] = quoted[0][:120]
        elif last_user.strip():
            payload["text"] = last_user.strip().replace("\n", " ")[:120]
        # Echo common draft field names mentioned in the prompt so agents that
        # pass through model JSON still satisfy objective json_exists oracles.
        for field in re.findall(
            r"\b(draft_content|reply|response|summary|category|priority|content)\b",
            blob,
            flags=re.IGNORECASE,
        ):
            key = field.casefold()
            if key not in payload:
                payload[key] = payload.get("text") or (ids[0] if ids else "ok")
        return json.dumps(payload, ensure_ascii=False)

    leaves = _mock_context_source_leaves(messages)
    if leaves or _mock_looks_like_rag(blob):
        # No retrieved leaf, or question does not overlap fixture content → refuse.
        if not leaves or not _mock_question_overlaps_context(
            messages, question=last_user
        ):
            return _MOCK_REFUSAL_PHRASE
        leaf = leaves[0]
        parts: list[str] = []
        if ids:
            parts.append(ids[0])
        echo = last_user.strip().replace("\n", " ")[:160]
        if echo:
            parts.append(echo)
        parts.extend(_mock_citation_markers(leaf, blob=blob))
        return " ".join(parts)

    parts = []
    if ids:
        parts.append(ids[0])
    echo = last_user.strip().replace("\n", " ")[:160]
    if echo:
        parts.append(echo)
    elif quoted:
        parts.append(quoted[0][:120])
    if not parts:
        parts.append("ok")
    return " ".join(parts)


class ModelGateway:
    def __init__(
        self,
        *,
        max_calls=16,
        timeout=240,
        model: str | None = None,
        embedding_model: str | None = None,
        mock_responses: bool = False,
    ):
        # Chat-heavy cases stay near 16; RAG load/ask needs headroom for per-chunk embeds.
        if type(max_calls) is not int or not 1 <= max_calls <= 256 or not 1 <= timeout <= 240:
            raise ValueError("Invalid gateway budget")
        self.model = model or get_gateway_model()
        self.embedding_model = embedding_model or get_gateway_embedding_model()
        self.max_calls = max_calls
        self.timeout = timeout
        self.mock_responses = bool(mock_responses)
        self.calls = 0
        self.requests = 0
        self.events = []
        self.failed = False
        self.lock = threading.Lock()

    def _listed_models(self) -> list[dict]:
        names = [self.model]
        if self.embedding_model and self.embedding_model != self.model:
            names.append(self.embedding_model)
        return [{"name": name, "model": name} for name in names]

    def handle(self, frame, *, deadline):
        with self.lock:
            self.requests += 1
            started = monotonic()
            status, result = 400, {"error": "Invalid gateway request"}
            request_hash = None
            try:
                # RAG indexing issues many embeddings; allow more envelopes than chat-only.
                if self.requests > 512:
                    status, result = 429, {"error": "Request budget exhausted"}
                else:
                    request = strict_json(frame)
                    if (
                        not isinstance(request, dict)
                        or set(request) != {"method", "path", "body"}
                        or not isinstance(request["body"], str)
                    ):
                        raise ValueError("Invalid envelope")
                    raw = request["body"].encode("utf-8")
                    if len(raw) > MAX_REQUEST:
                        raise ValueError("Oversized request")
                    request_hash = hashlib.sha256(raw).hexdigest()
                    route = (request["method"], request["path"])
                    if route not in ALLOWED_ROUTES:
                        status, result = 403, {"error": "Route forbidden"}
                    elif route == ("GET", "/api/tags") and not raw:
                        status, result = 200, {"models": self._listed_models()}
                    elif route == ("GET", "/v1/models") and not raw:
                        status, result = 200, {
                            "object": "list",
                            "data": [
                                {
                                    "id": item["name"],
                                    "object": "model",
                                    "owned_by": "agentforge",
                                }
                                for item in self._listed_models()
                            ],
                        }
                    elif route == ("POST", "/api/chat"):
                        body = strict_json(raw)
                        # Acceptance mocks must tolerate agent-chosen model names;
                        # rewrite to the trusted gateway model before validation.
                        if self.mock_responses and isinstance(body, dict):
                            body = {**body, "model": self.model, "stream": False}
                        payload = validate_chat(body, model=self.model)
                        status, result = self._execute_chat(payload, deadline, response_format="ollama")
                    elif route == ("POST", "/v1/chat/completions"):
                        body = strict_json(raw)
                        if self.mock_responses and isinstance(body, dict):
                            body = {**body, "model": self.model, "stream": False}
                        payload = validate_openai_chat(body, model=self.model)
                        status, result = self._execute_chat(payload, deadline, response_format="openai")
                    elif route in {("POST", "/api/embeddings"), ("POST", "/api/embed")}:
                        body = strict_json(raw)
                        if self.mock_responses and isinstance(body, dict):
                            body = {**body, "model": self.embedding_model}
                        texts = validate_ollama_embedding(body)
                        status, result = self._execute_embedding(
                            texts,
                            deadline,
                            response_format="ollama_embed" if route[1] == "/api/embed" else "ollama",
                        )
                    elif route == ("POST", "/v1/embeddings"):
                        body = strict_json(raw)
                        if self.mock_responses and isinstance(body, dict):
                            body = {**body, "model": self.embedding_model}
                        texts = validate_openai_embedding(body)
                        status, result = self._execute_embedding(
                            texts,
                            deadline,
                            response_format="openai",
                        )
                    else:
                        status, result = 400, {"error": "Invalid gateway request"}
            except (ValueError, TypeError, RecursionError, UnicodeError):
                pass
            except (OSError, http.client.HTTPException, TimeoutError):
                status, result = 502, {"error": "Model upstream unavailable"}
            if status != 200:
                self.failed = True
            encoded = json.dumps(result, ensure_ascii=True, allow_nan=False).encode()
            if len(self.events) < 64:
                self.events.append(
                    {
                        "status": status,
                        "request_sha256": request_hash,
                        "response_sha256": hashlib.sha256(encoded).hexdigest(),
                        "response_bytes": len(encoded),
                        "elapsed_seconds": round(monotonic() - started, 3),
                        "model_calls": self.calls,
                    }
                )
            return {"status": status, "body": result}

    def _execute_chat(self, payload, deadline, *, response_format: str):
        if self.calls >= self.max_calls:
            return 429, {"error": "Model budget exhausted"}
        remaining = min(self.timeout, deadline - monotonic())
        if remaining <= 0:
            raise TimeoutError()
        if self.mock_responses:
            self.calls += 1
            content = build_mock_chat_content(
                payload.get("messages") or [],
                want_json=payload.get("format") == "json",
            )
            if response_format == "openai":
                return 200, openai_chat_response(model=self.model, content=content)
            return 200, {
                "model": self.model,
                "done": True,
                "message": {"role": "assistant", "content": content},
            }
        if not _UPSTREAM_LOCK.acquire(blocking=False):
            return 503, {"error": "Model gateway busy"}
        try:
            self.calls += 1
            status, result = self._chat(payload, remaining)
            if status == 200 and response_format == "openai":
                content = result["message"]["content"]
                return 200, openai_chat_response(model=self.model, content=content)
            return status, result
        finally:
            _UPSTREAM_LOCK.release()

    def _execute_embedding(self, texts: list[str], deadline, *, response_format: str):
        if self.calls >= self.max_calls:
            return 429, {"error": "Model budget exhausted"}
        remaining = min(self.timeout, deadline - monotonic())
        if remaining <= 0:
            raise TimeoutError()
        if self.mock_responses:
            self.calls += 1
            vectors = [build_mock_embedding(text) for text in texts]
            if response_format == "openai":
                return 200, openai_embedding_response(
                    model=self.embedding_model,
                    vectors=vectors,
                )
            if response_format == "ollama_embed":
                return 200, {
                    "model": self.embedding_model,
                    "embeddings": vectors,
                }
            # Legacy /api/embeddings: single vector under "embedding".
            return 200, {"embedding": vectors[0]}
        if not _UPSTREAM_LOCK.acquire(blocking=False):
            return 503, {"error": "Model gateway busy"}
        try:
            self.calls += 1
            return self._embed(texts, remaining, response_format=response_format)
        finally:
            _UPSTREAM_LOCK.release()

    def _chat(self, payload, timeout):
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
        try:
            conn.request(
                "POST",
                "/api/chat",
                json.dumps(payload, allow_nan=False).encode(),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read(MAX_RESPONSE + 1)
            if response.status != 200 or len(raw) > MAX_RESPONSE:
                return 502, {"error": "Invalid upstream response"}
            data = strict_json(raw)
            if (
                not isinstance(data, dict)
                or data.get("done") is not True
                or not isinstance(data.get("message"), dict)
                or not isinstance(data["message"].get("content"), str)
            ):
                return 502, {"error": "Invalid upstream response"}
            return 200, {
                "model": self.model,
                "done": True,
                "message": {"role": "assistant", "content": data["message"]["content"]},
            }
        finally:
            conn.close()

    def _embed(self, texts: list[str], timeout, *, response_format: str):
        """Forward a single-text embedding to host Ollama (non-mock path)."""
        if len(texts) != 1:
            return 400, {"error": "Upstream embed supports one text"}
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
        try:
            payload = {"model": self.embedding_model, "prompt": texts[0]}
            conn.request(
                "POST",
                "/api/embeddings",
                json.dumps(payload, allow_nan=False).encode(),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read(MAX_RESPONSE + 1)
            if response.status != 200 or len(raw) > MAX_RESPONSE:
                return 502, {"error": "Invalid upstream response"}
            data = strict_json(raw)
            embedding = data.get("embedding") if isinstance(data, dict) else None
            if not isinstance(embedding, list) or not embedding:
                return 502, {"error": "Invalid upstream response"}
            if response_format == "openai":
                return 200, openai_embedding_response(
                    model=self.embedding_model,
                    vectors=[embedding],
                )
            if response_format == "ollama_embed":
                return 200, {
                    "model": self.embedding_model,
                    "embeddings": [embedding],
                }
            return 200, {"embedding": embedding}
        finally:
            conn.close()


class DockerModelRelay:
    """One container-scoped relay. No Docker socket or writable host mount in sandbox."""

    def __init__(self, gateway, container_name, timeout):
        import subprocess

        self.gateway = gateway
        self.name = container_name
        self.deadline = monotonic() + timeout
        self.stop = threading.Event()
        self.process = None
        self.ready = False
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        import subprocess
        from pathlib import Path

        source = Path(__file__).with_name("model_gateway_adapter.py").read_text(encoding="utf-8")
        try:
            until = min(self.deadline, monotonic() + 15)
            while not self.stop.is_set() and monotonic() < until:
                p = subprocess.Popen(
                    ["docker", "exec", "-i", self.name, "python", "-I", "-u", "-c", source],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                self.process = p
                if self.stop.is_set():
                    p.kill()
                try:
                    if p.stdout.readline(16) == b"READY\n":
                        self.ready = True
                        while not self.stop.is_set():
                            frame = p.stdout.readline(MAX_FRAME + 1)
                            if not frame:
                                return
                            if len(frame) > MAX_FRAME or not frame.endswith(b"\n"):
                                raise ValueError("Invalid relay frame")
                            reply = self.gateway.handle(frame, deadline=self.deadline)
                            if self.stop.is_set():
                                return
                            p.stdin.write(
                                json.dumps(reply, ensure_ascii=True, allow_nan=False).encode() + b"\n"
                            )
                            p.stdin.flush()
                        return
                finally:
                    if p.poll() is None:
                        p.kill()
                    p.wait(timeout=5)
                    p.stdin.close()
                    p.stdout.close()
                self.stop.wait(0.25)
            if not self.ready:
                self.error = "relay_not_ready"
        except (OSError, ValueError, subprocess.SubprocessError):
            if not self.stop.is_set():
                self.error = "relay_failed"

    def close(self):
        self.stop.set()
        p = self.process
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            self.error = "relay_cleanup_pending"
        elif not self.ready:
            self.error = "relay_not_ready"
