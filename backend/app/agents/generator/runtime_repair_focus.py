"""Extract focused pytest failure evidence for runtime repair prompts.

Domain-agnostic: parses pytest short-traceback output and pulls the cited
test bodies / nearby fixture constants from project files so the repair model
fixes the failing assertion instead of inventing unrelated root causes.
"""
from __future__ import annotations

import re
from typing import Any


_SUMMARY_FAILED = re.compile(
    r"^FAILED\s+(\S+?)(?:\s+-|$)",
    re.MULTILINE,
)
_TRACE_FILE_LINE = re.compile(
    r"^([^\s:]+(?:/|\\)[^\s:]+):(\d+):\s+in\s+(\S+)",
    re.MULTILINE,
)
_ASSERT_LINE = re.compile(
    r"^E\s+(AssertionError|Error|Failed):\s*(.*)$",
    re.MULTILINE,
)
_COMPARE_LINE = re.compile(
    r"^E\s+assert\s+(.+)$",
    re.MULTILINE,
)


def _pytest_section(stdout: str) -> str:
    """Drop pip install noise; keep the pytest run body when present."""
    text = stdout or ""
    markers = (
        "\n=========================== short test summary info ============================",
        "\n=================================== FAILURES ===================================",
        "\n============================= test session starts ==============================",
    )
    # Prefer content starting at FAILURES when available.
    fail_idx = text.find("=================================== FAILURES ===================================")
    if fail_idx >= 0:
        return text[fail_idx:]
    # Else strip leading pip logs after last "Successfully installed".
    installed = text.rfind("Successfully installed")
    if installed >= 0:
        nl = text.find("\n", installed)
        return text[nl + 1 :] if nl >= 0 else text
    return text


def extract_pytest_failure_focus(stdout: str | None, *, limit: int = 8) -> dict[str, Any]:
    """Parse pytest -q --tb=short stdout into structured failure focus."""
    section = _pytest_section(stdout or "")
    node_ids: list[str] = []
    for match in _SUMMARY_FAILED.finditer(section):
        node = match.group(1).strip()
        if node and node not in node_ids:
            node_ids.append(node)
        if len(node_ids) >= limit:
            break

    frames: list[dict[str, Any]] = []
    for match in _TRACE_FILE_LINE.finditer(section):
        path, line_s, func = match.group(1), match.group(2), match.group(3)
        path = path.replace("\\", "/")
        try:
            line_no = int(line_s)
        except ValueError:
            continue
        frames.append({"path": path, "line": line_no, "function": func})
        if len(frames) >= limit * 3:
            break

    assertions: list[str] = []
    for pattern in (_ASSERT_LINE, _COMPARE_LINE):
        for match in pattern.finditer(section):
            text = match.group(0).strip()
            if text not in assertions:
                assertions.append(text)
            if len(assertions) >= limit:
                break

    # Derive file::test pairs when summary lines are missing.
    if not node_ids:
        for frame in frames:
            func = frame.get("function") or ""
            path = frame.get("path") or ""
            if func.startswith("test_") and path:
                node = f"{path}::{func}"
                if node not in node_ids:
                    node_ids.append(node)
                if len(node_ids) >= limit:
                    break

    return {
        "failed_node_ids": node_ids,
        "traceback_frames": frames[: limit * 2],
        "assertion_messages": assertions,
        "failures_excerpt": section[:6000],
    }


def _function_span(source: str, name: str) -> str | None:
    """Return the source span of ``def name`` / ``async def name`` through next top-level def."""
    pattern = re.compile(
        rf"^(async\s+def|def)\s+{re.escape(name)}\s*\(",
        re.MULTILINE,
    )
    match = pattern.search(source)
    if match is None:
        return None
    start = match.start()
    # Next top-level def/class at column 0, or end of file.
    rest = source[match.end() :]
    next_top = re.search(r"\n(?:async\s+def|def|class)\s+\w+", rest)
    end = match.end() + next_top.start() if next_top else len(source)
    snippet = source[start:end].strip("\n")
    if len(snippet) > 4000:
        snippet = snippet[:4000] + "\n# ... truncated ..."
    return snippet


def _assignment_span(source: str, name: str) -> str | None:
    """Return a top-level constant / annotated assignment span for ``name``."""
    pattern = re.compile(
        rf"^{re.escape(name)}\s*(?::[^\n=]+)?=\s*",
        re.MULTILINE,
    )
    match = pattern.search(source)
    if match is None:
        return None
    start = match.start()
    rest = source[match.end() :]
    # Prefer stopping before next top-level name binding / def / class / decorator.
    next_bind = re.search(
        r"\n(?:[A-Z][A-Z0-9_]*\s*(?::[^\n=]+)?=|(?:async\s+def|def|class)\s+\w+|@\w+)",
        rest,
    )
    end = match.end() + next_bind.start() if next_bind else len(source)
    snippet = source[start:end].strip("\n")
    if len(snippet) > 2500:
        snippet = snippet[:2500] + "\n# ... truncated ..."
    return snippet


def _fixture_name_from_node(node_id: str, test_source: str) -> list[str]:
    """Collect fixture parameter names from the failing test's def signature."""
    func = node_id.rsplit("::", 1)[-1]
    match = re.search(
        rf"^(?:async\s+def|def)\s+{re.escape(func)}\s*\((.*?)\)\s*(?:->|:)",
        test_source,
        re.MULTILINE | re.DOTALL,
    )
    if match is None:
        return []
    params = match.group(1)
    names: list[str] = []
    for part in params.split(","):
        token = part.strip()
        if not token or token.startswith("*") or token == "self":
            continue
        name = token.split(":", 1)[0].split("=", 1)[0].strip()
        if name and name.isidentifier() and name not in names:
            names.append(name)
    return names


def collect_failure_snippets(
    files: dict[str, str],
    focus: dict[str, Any],
    *,
    max_snippets: int = 10,
) -> list[dict[str, str]]:
    """Pull failing test bodies and related fixture/helpers from project files."""
    snippets: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(path: str, label: str, body: str | None) -> None:
        if not body or not path:
            return
        key = (path, label)
        if key in seen:
            return
        seen.add(key)
        snippets.append({"path": path, "label": label, "content": body})

    node_ids = [
        item
        for item in (focus.get("failed_node_ids") or [])
        if isinstance(item, str)
    ]
    frames = focus.get("traceback_frames") or []

    for node in node_ids:
        if "::" not in node:
            continue
        path, func = node.split("::", 1)
        path = path.replace("\\", "/")
        # pytest may report tests/foo.py::TestClass::test_x — take last segment.
        func = func.rsplit("::", 1)[-1]
        source = files.get(path)
        if not isinstance(source, str):
            # Try basename match.
            for candidate, content in files.items():
                if candidate.replace("\\", "/").endswith("/" + path.split("/")[-1]) or candidate == path:
                    path, source = candidate, content
                    break
        if not isinstance(source, str):
            continue
        add(path, func, _function_span(source, func))
        fixture_names = _fixture_name_from_node(f"{path}::{func}", source)
        # Follow local fixtures to their upstream fixture parameters (conftest).
        expanded = list(fixture_names)
        for fixture in fixture_names:
            local_body = _function_span(source, fixture)
            if local_body:
                add(path, fixture, local_body)
                for upstream in _fixture_name_from_node(f"{path}::{fixture}", local_body):
                    if upstream not in expanded:
                        expanded.append(upstream)
        for fixture in expanded:
            for conf_path, conf_src in files.items():
                norm = conf_path.replace("\\", "/")
                if not norm.endswith("conftest.py"):
                    continue
                body = _function_span(conf_src, fixture)
                if body:
                    add(conf_path, fixture, body)
                ref_blob = f"{body or ''}\n{source}"
                for const in re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", ref_blob):
                    const_span = _assignment_span(conf_src, const)
                    if const_span:
                        add(conf_path, const, const_span)
        if len(snippets) >= max_snippets:
            break

    for frame in frames:
        if len(snippets) >= max_snippets:
            break
        path = str(frame.get("path") or "").replace("\\", "/")
        func = str(frame.get("function") or "")
        if path not in files or not func.startswith("test_"):
            # Also include implementation frames named in traceback.
            if path in files and func and not func.startswith("<"):
                add(path, func, _function_span(files[path], func))
            continue
        add(path, func, _function_span(files[path], func))

    return snippets[:max_snippets]


def apply_unique_edit(content: str, old: str, new: str) -> str:
    """Apply an exact unique edit; tolerate CRLF/LF mismatch for the anchor."""
    if not old:
        raise ValueError("Edit anchor must match exactly once.")
    if content.count(old) == 1:
        return content.replace(old, new, 1)
    # Normalize newlines on both sides and retry.
    variants = [
        (old.replace("\r\n", "\n"), new.replace("\r\n", "\n")),
        (old.replace("\n", "\r\n"), new.replace("\n", "\r\n")),
    ]
    for old_v, new_v in variants:
        if old_v == old and new_v == new:
            continue
        if content.count(old_v) == 1:
            return content.replace(old_v, new_v, 1)
    # Content may use CRLF while anchor uses LF.
    normalized = content.replace("\r\n", "\n")
    old_n = old.replace("\r\n", "\n")
    new_n = new.replace("\r\n", "\n")
    if normalized.count(old_n) == 1 and "\r\n" in content:
        updated = normalized.replace(old_n, new_n, 1)
        return updated.replace("\n", "\r\n")
    if normalized.count(old_n) == 1 and content == normalized:
        return normalized.replace(old_n, new_n, 1)
    count = content.count(old)
    raise ValueError(
        f"Edit anchor must match exactly once (matched {count} time(s))."
    )
