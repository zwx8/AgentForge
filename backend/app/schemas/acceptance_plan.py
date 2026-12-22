"""Declarative, immutable draft acceptance plans; no executable test code."""
from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from backend.app.schemas.project_plan import validate_project_path

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Argument = Annotated[str, StringConstraints(max_length=4000)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


def _unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {label}.")


def _strict_json(text: str):
    def reject(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite JSON number.")
        if isinstance(value, list):
            for item in value:
                finite(item)
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)

    try:
        value = json.loads(text, parse_constant=reject, object_pairs_hook=pairs)
        finite(value)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Expected strict finite JSON.") from exc
    return value


def coerce_json_equals_expected(expected) -> str | None:
    """Normalize json_equals.expected into strict JSON text.

    Models frequently emit bare words like pending instead of the required
    JSON string encoding "\\"pending\\"". Non-string values are re-encoded.
    """
    if expected is None:
        return None
    if not isinstance(expected, str):
        try:
            return json.dumps(expected, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return None
    text = expected.strip()
    if not text:
        return expected
    try:
        _strict_json(text)
        return text
    except ValueError:
        return json.dumps(text, ensure_ascii=False)


def _decoded_json_equals_value(expected: str | None):
    """Decode json_equals.expected to a Python value, or None if unusable."""
    if expected is None:
        return None
    coerced = coerce_json_equals_expected(expected)
    if coerced is None or not str(coerced).strip():
        return None
    try:
        return _strict_json(str(coerced).strip())
    except ValueError:
        return None


_STRINGISH_JSON_POINTER_MARKERS = (
    "category",
    "priority",
    "status",
    "level",
    "name",
    "label",
    "message",
    "type",
    "kind",
    "channel",
)


def _weak_json_equals_string(expected: str | None) -> bool:
    """True when json_equals compares to a truncated / placeholder string value.

    Reviewers repeatedly see models emit 'r' for refund, 'P' for P0, or "'" noise
    as json_equals expected. Those are not executable business oracles.
    """
    value = _decoded_json_equals_value(expected)
    if not isinstance(value, str):
        return False
    return _weak_contains_expected(value)


_NON_CATEGORY_LABEL_WORDS = frozenset({
    "classified",
    "classify",
    "classification",
    "category",
    "categories",
    "report",
    "count",
    "counts",
    "ticket",
    "tickets",
    "priority",
    "output",
    "result",
    "results",
    "value",
    "label",
    "type",
    "kind",
    "status",
})


def _json_equals_expected_unusable(
    expected: str | None,
    *,
    pointer: str | None = None,
    basis: str | None = None,
) -> bool:
    """True when json_equals.expected cannot objectively prove the named field.

    Catches truncated strings AND exit_code leakage (JSON number 0/1) into
    string-valued fields such as /category or when basis quotes a string label.
    Also rejects prose verbs like "classified"/"Report" on category or count fields.
    """
    if _weak_json_equals_string(expected):
        return True
    value = _decoded_json_equals_value(expected)
    pointer_blob = (pointer or "").casefold()
    if "category_counts" in pointer_blob or pointer_blob.rstrip("/").endswith("counts"):
        # Counts must be numeric; models often emit the word "Report".
        if isinstance(value, str) or value is None:
            return True
    if "category" in pointer_blob and "category_counts" not in pointer_blob:
        if isinstance(value, str) and value.casefold() in _NON_CATEGORY_LABEL_WORDS:
            return True
        evidence = _category_label_from_evidence(basis)
        if evidence and isinstance(value, str) and value.casefold() != evidence.casefold():
            # Basis names taxonomy label X but expected is another string (often a
            # subject keyword). Always treat as unusable so normalize can rewrite.
            return True
    if re.search(r"(?:^|/)priority$", pointer_blob):
        evidence_priority = _priority_token(basis)
        if (
            evidence_priority
            and isinstance(value, str)
            and value.strip() != evidence_priority
        ):
            return True
    # Numeric category_counts (including 0/1) are valid — do not treat them as
    # exit_code leakage just because the pointer substring contains "category".
    if "category_counts" in pointer_blob or pointer_blob.rstrip("/").endswith("counts"):
        return False
    if not isinstance(value, (int, float)) or value not in (0, 1):
        return False
    if any(marker in pointer_blob for marker in _STRINGISH_JSON_POINTER_MARKERS):
        return True
    if isinstance(basis, str) and re.search(
        r"['\"][A-Za-z\u4e00-\u9fff][^'\"]{0,40}['\"]",
        basis,
    ):
        return True
    return False


def _llm_must_be_mockable(*texts: str | None) -> bool:
    """True when requirement/criteria text demands mockable LLM calls."""
    blob = " ".join(text for text in texts if isinstance(text, str)).casefold()
    if not blob.strip():
        return False
    markers = (
        "mock",
        "mocked",
        "mockable",
        "必须 mock",
        "必须mock",
        "需 mock",
        "需要 mock",
        "可 mock",
        "可以 mock",
        "llm 调用必须",
        "调用必须 mock",
        "不调用真实",
        "不用真实模型",
        "禁止真实调用",
        "不得依赖真实模型",
        "不依赖真实 ollama",
        "不依赖真实模型",
    )
    return any(marker in blob for marker in markers)


def _priority_token(text: str | None) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    match = re.search(r"\bP[0-3]\b", text)
    return match.group(0) if match else None


def _docs_case_blob(*, case_id: str, case_kind: str | None, title: str | None) -> bool:
    blob = f"{case_id} {case_kind or ''} {title or ''}".casefold()
    return _word_in(blob, "readme", "docs", "documentation", "install_guide")


def _docs_keyword_from_text(*texts: str | None) -> str | None:
    """Evidence-backed docs/runtime tokens only — never invent or use ticket IDs.

    Matches substrings already present in basis/title/case text. The list is
    platform-level documentation vocabulary (install/run/config formats), not a
    business-domain template.
    """
    blob = " ".join(text for text in texts if isinstance(text, str)).casefold()
    if not blob.strip():
        return None
    mapping = (
        ("installation", "install"),
        ("install", "install"),
        ("ollama", "ollama"),
        ("pytest", "pytest"),
        ("examples", "example"),
        ("example", "example"),
        ("manual review", "review"),
        ("review", "review"),
        ("usage", "usage"),
        ("setup", "setup"),
        ("yaml", "yaml"),
        ("json", "json"),
        ("configuration", "configuration"),
        ("config", "config"),
    )
    for needle, token in mapping:
        if needle in blob:
            return token
    return None


def _docs_evidence_token(
    *,
    case_id: str,
    title: str | None,
    basis: str | None,
    expected: str | None = None,
) -> str | None:
    """Pick a concrete docs/oracle substring from evidenced text only."""
    weak = expected.strip() if isinstance(expected, str) else ""
    mapped = _docs_keyword_from_text(basis, title, case_id)
    if (
        weak
        and mapped
        and _weak_contains_expected(weak)
        and mapped.casefold().startswith(weak.casefold())
    ):
        return mapped

    if weak and _weak_contains_expected(weak):
        completed = _complete_truncated_literal(
            weak,
            basis=basis,
            title=f"{title or ''} {case_id}",
            fixtures=None,
            pointer=None,
        )
        if completed and not re.fullmatch(r"[A-Z]{1,5}\d{2,}", completed):
            return completed

    if mapped:
        return mapped

    for token in _evidence_literals(basis, title, case_id):
        if re.fullmatch(r"[A-Z]{1,5}\d{2,}", token):
            continue
        if token.casefold() in _TOKEN_SKIP or token.casefold() in _STATUS_CONTAINS_WORDS:
            continue
        if _is_configish_token(token):
            continue
        return token
    return None


def _evidence_literals(*texts: str | None) -> list[str]:
    """Collect concrete literals already present in oracle/fixture text."""
    found: list[str] = []
    seen: set[str] = set()

    def add(token: str | None) -> None:
        if not token:
            return
        cleaned = token.strip()
        if not cleaned or _weak_contains_expected(cleaned):
            return
        key = cleaned.casefold()
        if key in seen:
            return
        seen.add(key)
        found.append(cleaned)

    for text in texts:
        if not isinstance(text, str) or not text.strip():
            continue
        for match in re.findall(r"['\"]([^'\"]{2,80})['\"]", text):
            add(match)
        for match in re.findall(r"\bP[0-3]\b", text):
            add(match)
        for match in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,40}\b", text):
            if match.casefold() in _TOKEN_SKIP or match.casefold() in _STATUS_CONTAINS_WORDS:
                continue
            if _is_configish_token(match):
                continue
            add(match)
        for match in re.findall(r"[\u4e00-\u9fff]{2,20}", text):
            add(match)
    return found


def _fixture_rule_literals(fixtures: list | tuple | None) -> list[str]:
    """Category / priority literals from rule fixtures (keys + keyword values)."""
    found: list[str] = []
    if not fixtures:
        return found
    for fixture in fixtures:
        content = fixture.get("content") if isinstance(fixture, dict) else getattr(fixture, "content", None)
        if not isinstance(content, str) or not content.strip():
            continue
        found.extend(_evidence_literals(content))
        for match in re.findall(
            r"(?im)^(?:\s{2})?([a-z][a-z0-9_]{1,30}):\s*(?:$|\[|#)",
            content,
        ):
            if match.casefold() not in {"category_rules", "priority_rules", "keyword_boosts"}:
                if not _weak_contains_expected(match) and not _is_configish_token(match):
                    found.append(match)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    ordered: list[str] = []
    for token in found:
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(token)
    return ordered


def _complete_truncated_literal(
    weak: str,
    *,
    basis: str | None = None,
    title: str | None = None,
    fixtures: list | tuple | None = None,
    pointer: str | None = None,
) -> str | None:
    """If weak is a proper prefix of an evidenced literal, return the full literal."""
    if not isinstance(weak, str) or not weak.strip():
        return None
    needle = weak.strip()
    pointer_blob = (pointer or "").casefold()
    candidates = _evidence_literals(basis, title) + _fixture_rule_literals(fixtures)
    priority_hit = _priority_token(basis) or _priority_token(title)
    if "priority" in pointer_blob and priority_hit:
        return priority_hit
    if needle.casefold() == "p" and priority_hit:
        return priority_hit

    ranked: list[str] = []
    for token in candidates:
        if token.casefold().startswith(needle.casefold()) and len(token) > len(needle):
            ranked.append(token)
        elif needle in token and len(token) > len(needle) and re.fullmatch(r"[\u4e00-\u9fff]+", needle):
            # Truncated CJK char often appears inside a longer quoted keyword.
            if token.startswith(needle) or needle == token[0]:
                ranked.append(token)

    # Category fields store taxonomy labels (refund/logistics), not subject keywords.
    # Prefer evidenced ASCII category tokens even when the weak value was a CJK prefix.
    _category_noise = frozenset({
        "category", "categories", "rules", "rule", "keyword", "keywords",
        "subject", "content", "matches", "which", "ticket", "tickets",
        "priority", "priorities", "level", "levels", "output", "field",
        "fields", "pointer", "assert", "assertion", "triage", "classify",
        "classified", "classification", "report", "count", "counts",
    })
    if "category" in pointer_blob:
        category_labels = [
            token
            for token in candidates
            if token.isascii()
            and token.isalpha()
            and len(token) >= 4
            and token.casefold() not in _TOKEN_SKIP
            and token.casefold() not in _STATUS_CONTAINS_WORDS
            and token.casefold() not in _category_noise
            and not _is_configish_token(token)
            and (
                not needle.isascii()
                or token.casefold().startswith(needle.casefold())
                or len(needle) <= 1
            )
        ]
        if category_labels:
            def category_score(token: str) -> tuple[int, int]:
                bonus = 0
                if basis and re.search(rf"\b{re.escape(token)}\b", basis, flags=re.IGNORECASE):
                    bonus += 4
                if title and re.search(rf"\b{re.escape(token)}\b", title, flags=re.IGNORECASE):
                    bonus += 2
                return (bonus, len(token))

            category_labels.sort(key=category_score, reverse=True)
            return category_labels[0]

    if not ranked:
        return None

    def score(token: str) -> tuple[int, int]:
        bonus = 0
        if "priority" in pointer_blob and re.fullmatch(r"P[0-3]", token):
            bonus += 3
        if basis and token in basis:
            bonus += 2
        if re.fullmatch(r"[\u4e00-\u9fff]{2,}", token) and basis and token in (basis or ""):
            bonus += 1
        return (bonus, len(token))

    ranked.sort(key=score, reverse=True)
    return ranked[0]


def _category_label_from_evidence(*texts: str | None) -> str | None:
    """Prefer taxonomy labels (refund/other) over subject keywords (退款).

    Basis often quotes both a keyword and the category name. For /category
    pointers the field value is the taxonomy label, not the keyword.
    """
    blob = " ".join(text for text in texts if isinstance(text, str))
    if not blob.strip():
        return None
    for pattern in (
        # classified as refund / classified as "refund" / as refund category
        r"(?i)classified\s+as\s+['\"]?([A-Za-z][A-Za-z0-9_-]{1,40})['\"]?(?:\s+category)?",
        # category should/must/will be 'refund' — common reviewer/repair phrasing
        r"(?i)category(?:\s+should\s+be|\s+must\s+be|\s+will\s+be|\s+is|\s*[:=]|\s+as)\s*['\"]?([A-Za-z][A-Za-z0-9_-]{1,40})['\"]?",
        r"(?i)\bas\s+([A-Za-z][A-Za-z0-9_-]{1,40})\s+category\b",
        # categories.refund.keywords / category=refund in config paths
        r"(?i)categories\.([A-Za-z][A-Za-z0-9_-]{1,40})\.keywords",
    ):
        match = re.search(pattern, blob)
        if match:
            token = match.group(1).strip()
            if (
                token
                and not _weak_contains_expected(token)
                and token.casefold() not in _NON_CATEGORY_LABEL_WORDS
                and token.casefold() not in _STATUS_CONTAINS_WORDS
            ):
                return token
    for match in re.finditer(
        r"(?i)(?:classified\s+as|category(?:\s+should\s+be|\s+must\s+be|\s+will\s+be|\s+is|\s*[:=])|\bas)\s*['\"]([^'\"]{2,40})['\"]",
        blob,
    ):
        token = match.group(1).strip()
        if (
            token
            and not _weak_contains_expected(token)
            and token.casefold() not in _NON_CATEGORY_LABEL_WORDS
        ):
            return token
    ascii_quotes: list[str] = []
    for match in re.findall(r"['\"]([^'\"]{2,80})['\"]", blob):
        token = match.strip()
        if (
            token
            and token.isascii()
            and token.isalpha()
            and len(token) >= 3
            and token.casefold() not in _TOKEN_SKIP
            and token.casefold() not in _STATUS_CONTAINS_WORDS
            and token.casefold() not in _NON_CATEGORY_LABEL_WORDS
            and not _is_configish_token(token)
        ):
            ascii_quotes.append(token)
    if ascii_quotes:
        return ascii_quotes[-1]
    return None


def _numeric_count_from_basis(*texts: str | None) -> int | None:
    """Extract an explicit numeric count from basis/title prose."""
    blob = " ".join(text for text in texts if isinstance(text, str))
    if not blob.strip():
        return None
    between = re.search(r"(?i)between\s+(\d{1,4})\s+and\s+(\d{1,4})", blob)
    if between:
        low, high = int(between.group(1)), int(between.group(2))
        if low <= high:
            return (low + high) // 2
    for pattern in (
        r"(?i)count\s+(\d{1,4})\b",
        r"(?i)(\d{1,4})\s+(?:refund|logistics|quality|account|other|p0)?\s*tickets?\b",
        r"(?i)contain(?:s|ing)?\s+(\d{1,4})\b",
    ):
        match = re.search(pattern, blob)
        if match:
            return int(match.group(1))
    return _count_from_basis(*texts)


def _python_c_source(argv: list | tuple | None) -> str | None:
    """Return the python -c script body when argv is a one-liner probe."""
    args = [str(item) for item in (argv or ())]
    for index, item in enumerate(args):
        if item == "-c" and index + 1 < len(args):
            return args[index + 1]
        if item.endswith("python") or item.endswith("python.exe") or item == "python":
            continue
    return None


def _python_c_prints_json_bool(py_src: str | None) -> bool:
    """True when the probe intends a JSON true/false stdout oracle."""
    if not py_src:
        return False
    if re.search(
        r"print\s*\(\s*(['\"])true\1\s+if|print\s*\(\s*True\s+if",
        py_src,
    ):
        return True
    # print('key' in data and ...) — Python prints True/False, not JSON.
    if re.search(r"print\s*\(\s*[^)]*\bin\b[^)]*\)", py_src):
        return True
    if "json.dumps" in py_src and re.search(
        r"json\.dumps\s*\(\s*(True|False|bool\s*\(|.+\bin\b)",
        py_src,
    ):
        return True
    return False


def _python_c_prints_python_bool_literal(py_src: str | None) -> bool:
    """True when print() would emit Python True/False (invalid JSON text)."""
    if not py_src:
        return False
    if re.search(r"print\s*\(\s*(['\"])true\1\s+if", py_src):
        return False
    if "json.dumps" in py_src:
        return False
    return bool(re.search(r"print\s*\(\s*[^)]*\bin\b[^)]*\)", py_src)) or bool(
        re.search(r"print\s*\(\s*(True|False)\b", py_src)
    )


def rewrite_python_c_argv_for_json_bool(argv: list | tuple | None) -> list[str] | None:
    """Rewrite print(bool-expr) probes to emit JSON true/false for json_equals."""
    if not isinstance(argv, (list, tuple)):
        return None
    args = [str(item) for item in argv]
    py_src = _python_c_source(args)
    if not _python_c_prints_python_bool_literal(py_src):
        return None
    match = re.search(r"print\s*\((.*)\)\s*$", py_src or "", flags=re.DOTALL)
    if not match:
        return None
    expr = match.group(1).strip()
    if not expr:
        return None
    prefix = (py_src or "")[: match.start()]
    if "import json" not in prefix and "import json" not in expr:
        prefix = f"import json; {prefix}"
    new_src = f"{prefix}print(json.dumps(bool({expr})))"
    for index, item in enumerate(args):
        if item == "-c" and index + 1 < len(args):
            rewritten = list(args)
            rewritten[index + 1] = new_src
            return rewritten
    return None


_PROJECT_CONFIG_OPEN_WRITE = re.compile(
    r"""open\s*\(\s*(['"])(?P<path>(?!\{scratch\}/)(?!\{fixtures\}/)[^'"]+\.(?:ya?ml|json))\1\s*,\s*['"]w""",
    re.IGNORECASE,
)
_PROJECT_CONFIG_PATH_WRITE = re.compile(
    r"""(?:pathlib\.)?Path\s*\(\s*(['"])(?P<path>(?!\{scratch\}/)(?!\{fixtures\}/)[^'"]+\.(?:ya?ml|json))\1\s*\)\s*\.write_""",
    re.IGNORECASE,
)
_RESTORE_PROJECT_CONFIG = re.compile(
    r"""shutil\.copy\(\s*(['"])\{scratch\}/[^'"]+\1\s*,\s*(['"])(?!\{scratch\}/)(?!\{fixtures\}/)[^'"]+\.(?:ya?ml|json)\2\s*\)\s*;?\s*""",
    re.IGNORECASE,
)


def _python_c_project_config_write_paths(py_src: str | None) -> list[str]:
    """Project config/data files a python -c probe opens for write (not scratch)."""
    if not isinstance(py_src, str) or not py_src.strip():
        return []
    found: list[str] = []
    for pattern in (_PROJECT_CONFIG_OPEN_WRITE, _PROJECT_CONFIG_PATH_WRITE):
        for match in pattern.finditer(py_src):
            path = match.group("path").replace("\\", "/")
            if path not in found:
                found.append(path)
    return found


def _scratch_name_for_config(path: str) -> str:
    leaf = path.replace("\\", "/").rstrip("/").split("/")[-1] or "rules.yaml"
    return f"{{scratch}}/mutated_{leaf}"


def _inject_scratch_config_into_subprocess(py_src: str, scratch_config: str) -> str:
    """Append --config <scratch> to nested subprocess CLI lists when missing."""
    if re.search(r"""['"]--(?:config|rules|policy)['"]""", py_src):
        return py_src

    def _repl(match: re.Match[str]) -> str:
        body = match.group(1)
        if not re.search(r"""['"](?:main\.py|triage|batch|draft)['"]""", body):
            return match.group(0)
        if "--config" in body or "--rules" in body or "--policy" in body:
            return match.group(0)
        injected = body.rstrip()
        if injected and not injected.endswith(","):
            injected += ","
        injected += f" '--config', '{scratch_config}'"
        return match.group(0).replace(body, injected, 1)

    return re.sub(r"subprocess\.run\(\[(.*?)\]", _repl, py_src, count=1, flags=re.DOTALL)


def rewrite_python_c_inplace_config_mutation(
    argv: list | tuple | None,
) -> list[str] | None:
    """Rewrite probes that overwrite repo config files to mutate {scratch}/ copies.

    Models often shutil.copy + yaml.dump back into config/rules.yaml, then restore.
    Acceptance should not depend on mutating the project tree: write the mutated
    rules under {scratch}/ and pass --config/--rules to the nested CLI instead.
    """
    if not isinstance(argv, (list, tuple)):
        return None
    args = [str(item) for item in argv]
    py_src = _python_c_source(args)
    paths = _python_c_project_config_write_paths(py_src)
    if not paths or py_src is None:
        return None
    new_src = py_src
    scratch_targets: list[str] = []
    for path in paths:
        scratch = _scratch_name_for_config(path)
        scratch_targets.append(scratch)
        # open('config/rules.yaml', 'w') → open('{scratch}/mutated_rules.yaml', 'w')
        new_src = re.sub(
            rf"""open\s*\(\s*(['"]){re.escape(path)}\1\s*,\s*(['"])w\2""",
            f"open('{scratch}', 'w')",
            new_src,
            flags=re.IGNORECASE,
        )
        # Path('config/rules.yaml').write_* → Path('{scratch}/...').write_*
        new_src = re.sub(
            rf"""((?:pathlib\.)?Path\s*\(\s*)(['"]){re.escape(path)}\2(\s*\)\s*\.write_)""",
            lambda m, s=scratch: f"{m.group(1)}'{s}'{m.group(3)}",
            new_src,
            flags=re.IGNORECASE,
        )
    # Drop restore-to-project copies; scratch mutation needs no rollback.
    new_src = _RESTORE_PROJECT_CONFIG.sub("", new_src)
    primary = scratch_targets[0]
    new_src = _inject_scratch_config_into_subprocess(new_src, primary)
    if new_src == py_src:
        return None
    for index, item in enumerate(args):
        if item == "-c" and index + 1 < len(args):
            rewritten = list(args)
            rewritten[index + 1] = new_src
            return rewritten
    return None


def _category_priority_object_from_evidence(*texts: str | None) -> str | None:
    """Build root JSON object when basis names both category and priority."""
    blob = " ".join(text for text in texts if isinstance(text, str))
    if not blob.strip():
        return None
    category = None
    # Require a real separator after "category" so compound words like
    # category_counts / categoryCounts are never parsed as category=_counts.
    match = re.search(
        r"(?i)\bcategory\b(?:\s*(?:=|:|is\b|as\b)\s*|\s+)['\"]?([A-Za-z][A-Za-z0-9_]*)",
        blob,
    )
    if match:
        category = match.group(1)
    if category is not None and (
        category.startswith("_")
        or category.casefold() in {"counts", "count", "keys", "key", "field", "fields"}
    ):
        category = None
    if category is None:
        category = _category_label_from_evidence(*texts)
    priority = None
    match = re.search(
        r"(?i)\bpriority\b(?:\s*(?:should\s+be|[=:]|is\b|to)\s*|\s+)['\"]?(P[0-3])\b",
        blob,
    )
    if match:
        priority = match.group(1)
    if priority is None:
        # e.g. "VIP upgrade makes it P2"
        match = re.search(r"(?i)\b(?:makes\s+it|upgrade(?:s)?\s+to)\s+(P[0-3])\b", blob)
        if match:
            priority = match.group(1)
    if priority is None:
        priority = _priority_token(blob)
    if not category or not priority:
        return None
    if category.casefold() in _STATUS_CONTAINS_WORDS or _weak_contains_expected(category):
        return None
    return json.dumps({"category": category, "priority": priority}, ensure_ascii=False)


def _python_c_prints_category_priority_object(py_src: str | None) -> bool:
    """True when python -c dumps a dict-like category/priority result object.

    Must not fire on bool probes that merely mention category_counts keys.
    """
    if not py_src or "json.dumps" not in py_src:
        return False
    if _python_c_prints_json_bool(py_src) or _python_c_prints_python_bool_literal(py_src):
        return False
    if re.search(r"print\s*\(\s*len\s*\(", py_src):
        return False
    if re.search(r"json\.dumps\s*\(\s*\{", py_src):
        return True
    # e.g. json.dumps({"category": ..., "priority": ...}) built via dict()/keys.
    return bool(
        re.search(r"['\"]category['\"]", py_src)
        and re.search(r"['\"]priority['\"]", py_src)
    )


def _count_from_basis(*texts: str | None) -> int | None:
    blob = " ".join(text for text in texts if isinstance(text, str))
    # Digits must not be glued to a prior letter (P0 ticket / T015 tickets ≠ count 0/15).
    _num = r"(?<![A-Za-z_])(\d{1,4})"
    patterns = (
        # "15 tickets" / "exactly 15 tickets" / "15 loaded tickets"
        rf"(?i)(?:exactly\s+)?{_num}\s+(?:valid\s+|loaded\s+|parsed\s+)?tickets?\b",
        # "tickets which is 15" / "tickets = 15" — avoid field=value like high_amount=500
        rf"(?i)tickets?\b(?:\s+which)?\s+(?:is|are)\s+{_num}\b",
        rf"(?i)tickets?\s*=\s*{_num}\b",
        # "ticket count is 15" / "count of loaded tickets which is 15"
        # Brace quantifiers must be doubled inside rf"...{var}..." strings.
        rf"(?i)(?:ticket\s+)?count\b[^.\n]{{0,48}}\b(?:is|are|=)\s*{_num}\b",
        rf"(?i)\blen\b[^\d]{{0,12}}{_num}\b",
        # Chinese: 共15条 / 15条工单 / 工单数量为15
        rf"{_num}\s*条(?:工单|记录|数据)?",
        rf"(?:工单|记录)?数量(?:为|是|=)\s*{_num}",
    )
    for pattern in patterns:
        match = re.search(pattern, blob)
        if match:
            return int(match.group(1))
    return None


def _argv_has_llm_mock_flag(argv: list | tuple | None) -> bool:
    text = " ".join(str(item) for item in (argv or ())).casefold()
    return any(
        token in text
        for token in (
            "--mock-llm",
            "--mock_llm",
            "--offline-llm",
            "--llm-mock",
            "--no-llm",
            "--dry-run-llm",
        )
    )


def _argv_suggests_llm_cli(
    *,
    case_id: str | None = None,
    title: str | None = None,
    argv: list | tuple | None = None,
) -> bool:
    """True when argv/title looks like a draft/batch/--model LLM invocation."""
    argv_list = [str(item) for item in (argv or ())]
    argv_text = " ".join(argv_list).casefold()
    if not argv_text or argv_text.startswith("pytest"):
        return False
    if any(
        token in argv_text
        for token in ("--model", "ollama", "qwen", "llama", "gpt-", "deepseek")
    ):
        return True
    if re.search(r"(?:^|[\s/\\])draft(?:\s|$)", argv_text):
        return True
    case_blob = f"{case_id or ''} {title or ''}".casefold()
    if re.search(r"(?:^|[\s/\\])batch(?:\s|$)", argv_text) and any(
        token in case_blob for token in ("draft", "ollama", "llm", "回复", "文案")
    ):
        return True
    return False


_RAG_CLI_SUBCOMMANDS = frozenset(
    {
        "load",
        "ask",
        "interactive",
        "ingest",
        "index",
        "query",
        "chat",
        "search",
    }
)


def _argv_suggests_embedding_or_rag_cli(
    *,
    case_id: str | None = None,
    title: str | None = None,
    argv: list | tuple | None = None,
) -> bool:
    """True when argv/title looks like KB-QA load/ask/interactive (needs embeddings)."""
    argv_list = [str(item) for item in (argv or ())]
    argv_text = " ".join(argv_list).casefold()
    if argv_text.startswith("pytest"):
        return False
    tokens = [t.casefold().lstrip("./") for t in argv_list if str(t).strip()]
    # Subcommand usually appears early after optional entrypoint noise.
    for token in tokens[:6]:
        if token in _RAG_CLI_SUBCOMMANDS:
            return True
        # ``load`` / ``ask`` as path segments are uncommon; bare names matter.
        if token.rsplit("/", 1)[-1] in _RAG_CLI_SUBCOMMANDS:
            return True
    case_blob = f"{case_id or ''} {title or ''}".casefold()
    return any(
        marker in case_blob
        for marker in (
            "load",
            "ask",
            "interactive",
            "ingest",
            "index",
            "citation",
            "refusal",
            "知识库",
            "检索",
        )
    )


def _looks_like_llm_cli_invocation(
    *,
    case_id: str | None = None,
    title: str | None = None,
    argv: list | tuple | None = None,
) -> bool:
    """True when a CLI step likely hits an LLM without platform mock or --mock-llm."""
    argv_list = [str(item) for item in (argv or ())]
    if _argv_has_llm_mock_flag(argv_list):
        return False
    if _argv_suggests_llm_cli(case_id=case_id, title=title, argv=argv_list):
        return True
    return _argv_suggests_embedding_or_rag_cli(
        case_id=case_id, title=title, argv=argv_list
    )


def _strip_env_assignments_from_argv(argv: list | tuple | None) -> list[str] | None:
    """Drop KEY=VALUE argv prefixes (invalid harness form); return None if unchanged."""
    if not isinstance(argv, list) and not isinstance(argv, tuple):
        return None
    cleaned: list[str] = []
    changed = False
    for item in argv:
        text = str(item)
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=\S+", text):
            changed = True
            continue
        cleaned.append(text)
    return cleaned if changed else None


def _normalize_model_flag_in_argv(
    argv: list | tuple | None,
    *,
    platform_model: str | None = None,
) -> list[str] | None:
    """Rewrite ``--model <name>`` to the trusted gateway model; None if unchanged.

    Only touches the long ``--model`` flag (not ``-m``, which is ambiguous with
    ``python -m``).
    """
    if not isinstance(argv, list) and not isinstance(argv, tuple):
        return None
    try:
        from backend.app.sandbox.model_gateway import get_gateway_model

        allowed = (platform_model or get_gateway_model()).strip()
    except Exception:
        allowed = (platform_model or "").strip()
    if not allowed:
        return None
    cleaned = [str(item) for item in argv]
    changed = False
    index = 0
    while index < len(cleaned):
        if cleaned[index] == "--model" and index + 1 < len(cleaned):
            if cleaned[index + 1] != allowed:
                cleaned[index + 1] = allowed
                changed = True
            index += 2
            continue
        index += 1
    return cleaned if changed else None


def _is_help_like_step(
    *,
    case_id: str | None = None,
    case_kind: str | None = None,
    argv: list | tuple | None = None,
    title: str | None = None,
    basis: str | None = None,
) -> bool:
    case_blob = f"{case_id or ''} {case_kind or ''}".casefold()
    title_blob = (title or "").casefold()
    basis_blob = (basis or "").casefold()
    argv_text = " ".join(str(item) for item in (argv or ())).casefold()
    if "--help" in argv_text or "-h" in argv_text.split():
        return True
    if case_kind == "startup" or _word_in(case_blob, "startup", "help"):
        return True
    return _word_in(basis_blob, "help", "usage") or _word_in(title_blob, "help", "usage")


def suggest_json_equals_expected(
    *,
    case_id: str,
    case_kind: str | None = None,
    argv: list | tuple | None = None,
    title: str | None = None,
    basis: str | None = None,
    fixtures: list | tuple | None = None,
    pointer: str | None = None,
    expected: str | None = None,
) -> str | None:
    """Full JSON string encoding for a truncated json_equals string expected.

    Only rewrites from evidence in basis/title/fixtures. Returns None when unsafe.
    """
    decoded = _decoded_json_equals_value(expected)
    if not _json_equals_expected_unusable(expected, pointer=pointer, basis=basis):
        return None
    weak = decoded if isinstance(decoded, str) else None
    pointer_blob = (pointer or "").casefold()
    is_root = pointer is None or pointer == ""
    py_src = _python_c_source(argv)

    # Root oracles: match python -c stdout shape before guessing from prose.
    # Bool/len probes must win over category/priority object synthesis — otherwise
    # basis text like "category_counts" invents {"category":"_counts",...}.
    if is_root and py_src:
        if re.search(r"print\s*\(\s*len\s*\(", py_src):
            count = _count_from_basis(basis, title)
            return json.dumps(count) if count is not None else None
        if _python_c_prints_json_bool(py_src) or _python_c_prints_python_bool_literal(py_src):
            return "true"
        if _python_c_prints_category_priority_object(py_src):
            return _category_priority_object_from_evidence(basis, title)
    if is_root:
        obj = _category_priority_object_from_evidence(basis, title)
        basis_title = f"{basis or ''} {title or ''}".casefold()
        if (
            obj
            and re.search(r"\bcategory\b", basis_title)
            and re.search(r"\bpriority\b", basis_title)
            and "category_counts" not in basis_title
            and "p0_tickets" not in basis_title
        ):
            return obj

    # Category fields store taxonomy labels, not subject keywords.
    if "category" in pointer_blob and "category_counts" not in pointer_blob:
        label = _category_label_from_evidence(basis, title)
        if label:
            return json.dumps(label, ensure_ascii=False)

    # /category_counts/... must be a number (e.g. 1), never prose like "Report".
    if "category_counts" in pointer_blob or pointer_blob.rstrip("/").endswith("counts"):
        count = _numeric_count_from_basis(basis, title)
        if count is not None:
            return json.dumps(count)

    if isinstance(weak, str) and _weak_contains_expected(weak):
        completed = _complete_truncated_literal(
            weak,
            basis=basis,
            title=title,
            fixtures=fixtures,
            pointer=pointer,
        )
        if completed:
            return json.dumps(completed, ensure_ascii=False)

    # Prefer quoted / priority evidence over ticket IDs for field oracles.
    if "priority" in pointer_blob:
        priority = _priority_token(basis) or _priority_token(title)
        if priority:
            return json.dumps(priority, ensure_ascii=False)

    # Root string hints are unsafe when the probe prints an object/bool/count.
    if not is_root or not py_src:
        quoted = _quoted_hint(basis) or _quoted_hint(title)
        if quoted and quoted.casefold() not in _STATUS_CONTAINS_WORDS:
            if not (re.fullmatch(r"[A-Z]{1,5}\d{2,}", quoted) and "category" in pointer_blob):
                return json.dumps(quoted, ensure_ascii=False)

    for token in _evidence_literals(basis, title) + _fixture_rule_literals(fixtures):
        if "category" in pointer_blob and (
            token.isascii() and token.isalpha() and len(token) >= 4
        ):
            return json.dumps(token, ensure_ascii=False)
        if "priority" in pointer_blob and re.fullmatch(r"P[0-3]", token):
            return json.dumps(token, ensure_ascii=False)

    # Last resort: generic contains suggestion, but never ticket-style IDs for
    # category/priority pointers or docs cases. Never for root python -c probes.
    if is_root and py_src:
        return None
    suggestion = suggest_contains_expected(
        case_id=case_id,
        case_kind=case_kind,
        assertion_kind="stdout_contains",
        argv=argv,
        title=title,
        basis=basis,
        fixtures=fixtures,
        expected=weak if isinstance(weak, str) else None,
    )
    if suggestion is None:
        return None
    if re.fullmatch(r"[A-Z]{1,5}\d{2,}", suggestion) and (
        "category" in pointer_blob or "priority" in pointer_blob
        or _docs_case_blob(case_id=case_id, case_kind=case_kind, title=title)
    ):
        return None
    return json.dumps(suggestion, ensure_ascii=False)


def _acceptance_assertion_json_schema(schema: dict) -> None:
    properties = schema["properties"]
    kinds = properties["kind"]["enum"]

    value_branch = {
        "type": "object",
        "additionalProperties": False,
        "properties": deepcopy(properties),
        "required": ["kind", "basis", "expected"],
    }

    value_branch["properties"]["kind"] = {
        "type": "string",
        "enum": [k for k in kinds if k != "json_exists"],
    }

    value_branch["properties"]["expected"] = {
        "type": "string",
        "minLength": 1,
        "maxLength": 8000,
        "pattern": r"\S",
    }

    exists_branch = {
        "type": "object",
        "additionalProperties": False,
        "properties": deepcopy(properties),
        "required": ["kind", "basis", "pointer"],
    }

    exists_branch["properties"]["kind"] = {
        "type": "string",
        "enum": ["json_exists"],
    }

    exists_branch["properties"]["expected"] = {
        "type": "null",
    }

    schema.pop("properties", None)
    schema.pop("required", None)
    schema.pop("additionalProperties", None)

    schema["anyOf"] = [
        value_branch,
        exists_branch,
    ]


OBJECTIVE_ASSERTION_KINDS = (
    "exit_code",
    "stdout_contains",
    "stdout_not_contains",
    "stderr_contains",
    "stderr_not_contains",
    "json_equals",
    "json_number_close",
    "json_exists",
)


_WEAK_CONTAINS_EXACT = frozenset({
    # Single-digit / bracket placeholders the planner keeps inventing.
    "0", "1",
    "[", "]", "{", "}", "()", "[]", "{}", ":", ",", ".",
})

# Meta / template words that look complete but never appear in real CLI stdout.
# Regression: 37bf used [filename], pending, hints, Config, no-gating as oracles.
_META_CONTAINS_PLACEHOLDERS = frozenset({
    "[filename]",
    "[file]",
    "[filepath]",
    "[path]",
    "[source]",
    "[doc]",
    "[document]",
    "<filename>",
    "<file>",
    "<source>",
    "filename",
    "no-gating",
    "no_gating",
    "nogating",
    "hints",
    "config",
    "placeholder",
    "todo",
    "tbd",
    "changeme",
    "example",
    "normalized weak oracle",
    "normalized brittle tip oracle",
    "normalized review phrase",
    "normalized stopword not_contains",
})


def _is_heal_annotation_bracket(inner: str | None) -> bool:
    """True when a [...] span is a heal marker, not a citation leaf."""
    if not isinstance(inner, str) or not inner.strip():
        return False
    blob = inner.strip().casefold()
    return blob.startswith("normalized ") or blob in {
        "normalized weak oracle",
        "normalized brittle tip oracle",
        "normalized review phrase",
        "normalized stopword not_contains",
    }


def _is_meta_placeholder_expected(expected: str | None) -> bool:
    """True when expected is a meta template, not a real stdout/stderr substring."""
    if not isinstance(expected, str) or not expected.strip():
        return False
    text = expected.strip()
    if text.casefold() in _META_CONTAINS_PLACEHOLDERS:
        return True
    # "Source: filename" / "来源: path" without brackets — still a template slot.
    bare = text.casefold()
    if re.fullmatch(
        r"(?:source|来源|file|doc|path)\s*:\s*"
        r"(?:filename|file|path|name|source|document|doc|placeholder)",
        bare,
    ):
        return True
    # Bracket/angle templates that name file/source/path slots.
    if re.fullmatch(r"[\[<][^\]>]{0,80}[\]>]", text):
        inner = text[1:-1].strip()
        inner_cf = inner.casefold()
        if inner_cf in _META_CONTAINS_PLACEHOLDERS:
            return True
        if any(
            token in inner_cf
            for token in ("filename", "filepath", "placeholder", "<file", "<path")
        ):
            return True
        # [Source: filename] / [来源: file] — label is real, slot is not.
        if ":" in inner:
            _, _, rest = inner.partition(":")
            rest_cf = rest.strip().casefold()
            if rest_cf in _META_CONTAINS_PLACEHOLDERS or rest_cf in {
                "file",
                "name",
                "path",
                "source",
                "doc",
                "document",
            }:
                return True
            if any(
                token in rest_cf
                for token in ("filename", "filepath", "placeholder")
            ):
                return True
        elif any(
            token in inner_cf
            for token in ("file", "name", "source", "path", "doc", "placeholder")
        ) and not re.search(r"\.[a-z0-9]{1,8}\b", inner_cf):
            # Bare [source] / [file] without a real extension leaf.
            return True
    return False


def _weak_contains_expected(expected: str | None) -> bool:
    """True when a contains-oracle looks like a placeholder, not a business check."""
    if expected is None:
        return True
    text = expected.strip()
    if not text:
        return True
    if text in _WEAK_CONTAINS_EXACT:
        return True
    if _is_meta_placeholder_expected(text):
        return True
    # Punctuation / brackets only.
    if all(ch in "[]{}().,:;!?'\"`~@#$%^&*_+=|\\/<> -" for ch in text):
        return True
    # Single-character substrings ("c", "p", "u", "E", "f") are not business proof.
    # Allow multi-digit / non-trivial numeric results such as "6" or "14".
    if len(text) < 2:
        return not text.isdigit() or text in {"0", "1"}
    # Two-char all-digit 00/01 still weak; require a real word or meaningful number.
    if text.isdigit() and int(text) <= 1:
        return True
    return False


_TOKEN_SKIP = frozenset({
    "true", "false", "null", "argv", "stdin", "stdout", "stderr", "exit",
    "code", "test", "harness", "main", "python", "script", "module", "case",
    "step", "json", "none", "nulls", "output", "should", "contain", "indicate",
    "verify", "return", "returns", "without", "with", "from", "fixture",
    "status", "all", "the", "and", "for", "tools", "tool", "tests", "passed",
    "confirm", "according", "input", "schema", "constraints", "customer",
    "modify", "query", "approve", "approval", "valid", "invalid", "token",
    "lifecycle", "manager", "execute", "unit", "coverage", "complete",
    "agentspec", "normalized", "weak", "oracle", "basis", "expected",
})


def _word_in(text: str, *words: str) -> bool:
    # Treat snake_case / kebab-case identifiers as separate tokens.
    normalized = text.replace("_", " ").replace("-", " ")
    for word in words:
        if not word:
            continue
        variants = {word, word.replace("_", " ").replace("-", " ")}
        for variant in variants:
            if " " in variant:
                if re.search(re.escape(variant), normalized, flags=re.IGNORECASE):
                    return True
                continue
            if re.search(rf"\b{re.escape(variant)}\b", normalized, flags=re.IGNORECASE):
                return True
            if re.search(rf"(^|_|-){re.escape(variant)}(_|-|$)", text, flags=re.IGNORECASE):
                return True
    return False


def _is_configish_token(token: str) -> bool:
    """Skip schema/config field names mistaken for business substrings."""
    if not token or "_" not in token:
        return False
    # snake_case identifiers like customer_level_bonus are config keys, not oracle text.
    if token == token.lower() and re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+", token):
        return True
    return False


def _token_from_text(text: str | None) -> str | None:
    """Pick a stable alphanumeric token from title/stdin for contains rewrites."""
    if not isinstance(text, str) or not text.strip():
        return None
    candidates = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text)
    for candidate in sorted(candidates, key=len, reverse=True):
        if candidate.casefold() in _TOKEN_SKIP:
            continue
        if _is_configish_token(candidate):
            continue
        return candidate
    return None


def _quoted_hint(text: str | None) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    for match in re.findall(r"['\"]([^'\"]{2,80})['\"]", text):
        hint = match.strip()
        if hint and not _weak_contains_expected(hint):
            return hint
    return None


_STATUS_CONTAINS_WORDS = frozenset({
    "pending", "approved", "rejected", "success", "error", "ok", "fail", "failed",
    "passed", "usage", "message",
})

# Soft tip / failure vocabulary that is too brittle for contains oracles.
# Prefer a longer concrete phrase (e.g. 无法连接) evidenced in basis/fixtures.
_GENERIC_TIP_CONTAINS_WORDS = frozenset({
    "error", "errors", "fail", "failed", "failure", "success", "ok", "passed",
    "错误", "失败", "成功", "异常", "不可用", "警告",
})


def _is_generic_tip_contains_expected(expected: str | None) -> bool:
    """True when contains-expected is only a soft tip/status word, not business proof."""
    if not isinstance(expected, str) or not expected.strip():
        return True
    text = expected.strip()
    if text.casefold() in {item.casefold() for item in _GENERIC_TIP_CONTAINS_WORDS}:
        return True
    if text in _GENERIC_TIP_CONTAINS_WORDS:
        return True
    return False


def _missing_file_case_focus(
    *,
    case_id: str | None = None,
    title: str | None = None,
    basis: str | None = None,
    argv: list | tuple | None = None,
) -> bool:
    """True when the case is about a missing/nonexistent input path."""
    blob = f"{case_id or ''} {title or ''} {basis or ''}".casefold()
    argv_blob = " ".join(str(item) for item in (argv or ())).casefold()
    needles = (
        "nonexistent",
        "non-existent",
        "not found",
        "no such file",
        "missing file",
        "missing path",
        "filenotfound",
        "file not found",
        "不存在",
        "找不到",
        "缺失",
        "无效路径",
    )
    if any(token in blob for token in needles):
        return True
    if "load" in argv_blob and any(
        token in argv_blob for token in ("nonexistent", "missing", "does_not_exist", "not_found")
    ):
        return True
    return False


def _preferred_missing_file_tip_from_text(*parts: str | None) -> str | None:
    """Concrete missing-path phrase for load/import negative cases."""
    blob = "\n".join(part for part in parts if isinstance(part, str) and part.strip())
    preferred = (
        "FileNotFoundError",
        "No such file",
        "not found",
        "不存在",
        "找不到",
        "文件不存在",
        "路径不存在",
    )
    if blob:
        for phrase in preferred:
            if phrase.casefold() in blob.casefold() or (
                not phrase.isascii() and phrase in blob
            ):
                return phrase
    return "不存在"


def _preferred_failure_tip_from_text(*parts: str | None) -> str | None:
    """Pick a concrete failure-tip phrase from basis/title quotes when present."""
    blob = "\n".join(part for part in parts if isinstance(part, str) and part.strip())
    if not blob:
        return None
    preferred = (
        "无法连接",
        "连接被拒绝",
        "Connection refused",
        "model unavailable",
        "模型不可用",
        "生成提醒失败",
        "无法连接到本地模型",
    )
    for phrase in preferred:
        if phrase.casefold() in blob.casefold() or (
            not phrase.isascii() and phrase in blob
        ):
            return phrase
    for match in re.findall(r"['\"]([^'\"]{3,40})['\"]", blob):
        hint = match.strip()
        if hint and not _is_generic_tip_contains_expected(hint):
            return hint
    return None


def _is_unit_test_runner_argv(argv: list | tuple | None) -> bool:
    """True when argv is pytest/unittest discovery, not product CLI behavior."""
    if not argv:
        return False
    args = [str(item).strip() for item in argv if str(item).strip()]
    if not args:
        return False
    joined = " ".join(args).casefold()
    if args[0].casefold() in {"pytest", "unittest", "py.test"}:
        return True
    if "pytest" in joined and any(
        token in joined
        for token in ("-q", "--tb", "tests/", "tests\\", " discover", "test_")
    ):
        # Product CLIs rarely take a literal pytest subcommand with runner flags.
        if args[0].casefold() in {"-m", "python", "python3", "py"} or "-m" in args:
            return True
    for index, item in enumerate(args):
        if item == "-m" and index + 1 < len(args):
            mod = args[index + 1].casefold()
            if mod in {"pytest", "unittest", "py.test"}:
                return True
    if "unittest" in joined and "discover" in joined:
        return True
    # script launch often receives argv without the python prefix.
    if args[0].casefold() == "-m" and len(args) > 1 and args[1].casefold() in {
        "pytest",
        "unittest",
        "py.test",
    }:
        return True
    return False


def _is_engineering_suite_acceptance_case(
    *,
    case_id: str | None = None,
    title: str | None = None,
    argv: list | tuple | None = None,
) -> bool:
    """True when a case only re-runs the engineering suite (must not be acceptance)."""
    if _is_unit_test_runner_argv(argv):
        return True
    blob = f"{case_id or ''} {title or ''}".casefold()
    if not blob.strip():
        return False
    id_markers = (
        "pytest_all",
        "pytest_pass",
        "unittest_discover",
        "unittest_all",
        "unit_tests_execution",
        "run_pytest",
        "run_unittest",
    )
    if any(marker in blob.replace("-", "_") for marker in id_markers):
        return True
    if ("pytest" in blob or "unittest" in blob or "单元测试" in (case_id or "") + (title or "")) and any(
        token in blob for token in ("pass", "通过", "discover", "suite", "all_test")
    ):
        return True
    return False


def _criterion_is_engineering_test_only(text: str | None) -> bool:
    """True when a criterion only demands pytest/unittest suite green."""
    if not isinstance(text, str) or not text.strip():
        return False
    blob = text.casefold()
    has_runner = any(
        token in blob
        for token in (
            "pytest",
            "unittest",
            "单元测试",
            "automated tests",
            "自动化测试",
            "tests/",
            "test suite",
        )
    )
    has_pass = any(
        token in blob
        for token in ("通过", "全部通过", "all pass", "pass", "green", "passed")
    )
    # "Automated tests in tests/ pass without live Ollama" style suite-only rows.
    mocked_suite = (
        has_runner
        and any(
            token in blob
            for token in ("mock", "mocked", "without requiring a live", "no live", "offline")
        )
    )
    return (has_runner and has_pass) or mocked_suite


def _criterion_is_static_architecture_only(text: str | None) -> bool:
    """True when a criterion is a static/source architecture constraint.

    Examples: forbid torch/sentence-transformers, require httpx-only embeddings,
    or assert the project contains no approval_token plumbing. These are enforced
    in planning/codegen/tests, not via black-box CLI acceptance cases.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    blob = text.casefold()
    heavy = any(
        token in blob
        for token in (
            "sentence-transformers",
            "sentence_transformers",
            "torch",
            "tensorflow",
            "transformers",
            "faiss-gpu",
            "llama-cpp",
            "vllm",
            "重型",
            "heavy ml",
            "heavy-ml",
            "heavy stacks",
            "heavy ml libraries",
        )
    )
    dependency_ban = any(
        token in blob
        for token in (
            "不依赖",
            "不得依赖",
            "禁止依赖",
            "不要依赖",
            "不得使用",
            "禁止使用",
            "不导入",
            "不得导入",
            "不引入",
            "仅通过 httpx",
            "仅通过httpx",
            "only through httpx",
            "only via httpx",
            "must not depend",
            "must not use",
            "must not import",
            "without depending",
            "without importing",
            "without requiring",
            "without using",
            "does not import",
            "do not import",
            "runs without",
            "run without",
            "running without",
            "no importing",
            # 6723 English: allowlist / requirements.txt inspections.
            "declares only",
            "declare only",
            "only httpx",
            "no heavy",
            "appear in requirements",
            "requirements.txt",
            "third-party dependencies",
        )
    )
    if heavy and dependency_ban:
        return True
    approval = any(
        token in blob
        for token in (
            "approval_token",
            "approval tokens",
            "approval.py",
            "approval cli",
            "approval workflow",
            "approval gating",
            "requires_approval",
            "approve subcommand",
            "approve command",
            "审批",
        )
    )
    # "No approval workflow… tools are ungated" (1a26 crit12): bare "approval"
    # plus ungated/no-gating is still a static architecture constraint.
    if not approval and "approval" in blob and any(
        token in blob
        for token in (
            "ungated",
            "no gating",
            "without gating",
            "no-gating",
            "workflow",
            "gating",
        )
    ):
        approval = True
    if not approval and any(
        token in blob for token in ("ungated", "no gating", "without gating", "no-gating")
    ):
        approval = True
    absent = any(
        token in blob
        for token in (
            "不存在",
            "不得有",
            "不要有",
            "不得包含",
            "不应包含",
            "不包含",
            "无任何",
            "没有",
            "must not contain",
            "must not include",
            "no approval",
            "without approval",
            "not required",
            "ungated",
            "no gating",
            "without gating",
            "no-gating",
            "execute immediately",
            "禁止",
            # 6723: "No tool … requires_approval" / "neither … nor … approval_token".
            "no tool",
            "neither",
            "nor any",
            "does not define",
            "do not define",
            "sets requires_approval=true",
            "sets requires_approval = true",
        )
    )
    return approval and absent


# Single-letter CLI heads models invent (6723: l/a instead of load/ask).
_CLI_SUBCOMMAND_ABBREVIATIONS = {
    "l": "load",
    "a": "ask",
    "i": "interactive",
    "q": "query",
    "e": "export",
    "d": "draft",
    "b": "batch",
    "g": "ingest",
    "r": "remind",
    "u": "update",
}


def expand_cli_subcommand_abbreviations(
    argv: list | tuple | None,
    *,
    evidence: str | None = None,
) -> list[str] | None:
    """Expand a lone single-letter argv head into a full CLI subcommand.

    Argparse does not accept abbreviations by default. Only rewrite when the
    full verb is evidenced in criteria/title/basis/request, or the remaining
    argv strongly suggests load (fixture path) / ask (question text).
    """
    if not isinstance(argv, (list, tuple)) or not argv:
        return list(argv) if isinstance(argv, (list, tuple)) else None
    head = str(argv[0]).strip()
    if len(head) != 1 or not head.isalpha():
        return [str(item) for item in argv]
    full = _CLI_SUBCOMMAND_ABBREVIATIONS.get(head.casefold())
    if full is None:
        return [str(item) for item in argv]
    blob = (evidence or "").casefold()
    rest = [str(item) for item in argv[1:]]
    evidenced = full in blob or f" {full} " in f" {blob} "
    if not evidenced and rest:
        token0 = rest[0]
        token0_cf = token0.casefold()
        if full == "load" and (
            "{fixtures}" in token0_cf
            or token0_cf.endswith((".txt", ".md", ".pdf", ".json"))
            or "/" in token0
            or "\\" in token0
        ):
            evidenced = True
        if full == "ask" and (
            "?" in token0
            or "？" in token0
            or len(token0) >= 8
            or any(ch.isspace() for ch in token0)
        ):
            evidenced = True
        if full == "interactive" and not rest:
            evidenced = True
    if not evidenced:
        return [str(item) for item in argv]
    return [full, *rest]


def argv_has_cli_subcommand_abbreviation(argv: list | tuple | None) -> str | None:
    """Return the expanded verb when argv[0] is a known single-letter abbreviation."""
    if not isinstance(argv, (list, tuple)) or not argv:
        return None
    head = str(argv[0]).strip()
    if len(head) != 1 or not head.isalpha():
        return None
    return _CLI_SUBCOMMAND_ABBREVIATIONS.get(head.casefold())


def _criterion_skipped_in_acceptance_coverage(text: str | None) -> bool:
    """True when acceptance drafts may leave this criterion uncovered."""
    return (
        _criterion_is_engineering_test_only(text)
        or _is_engineering_whitebox_criterion(text)
        or _criterion_is_static_architecture_only(text)
    )


def _fixture_business_token(fixtures: list | tuple | None) -> str | None:
    """Prefer a concrete fixture value (e.g. customer/company name) over status words."""
    if not fixtures:
        return None
    for fixture in fixtures:
        content = None
        if isinstance(fixture, dict):
            content = fixture.get("content")
        else:
            content = getattr(fixture, "content", None)
        if not isinstance(content, str) or not content.strip():
            continue
        # Prefer string values of identity-like JSON keys (generic, not a business template).
        for match in re.findall(
            r'(?i)"(?:[a-z0-9_]*id|[a-z0-9_]*name|title|subject|company|customer)"\s*:\s*"([^"]{2,80})"',
            content,
        ):
            token = match.strip()
            if (
                token
                and not _weak_contains_expected(token)
                and token.casefold() not in _STATUS_CONTAINS_WORDS
                and not _is_configish_token(token)
            ):
                return token
        for match in re.findall(
            r"(?i)(?:company|customer|name|title)\s*[:=]\s*['\"]?([A-Za-z][A-Za-z0-9 _-]{2,60})",
            content,
        ):
            token = match.strip().strip("\"'")
            if token and not _weak_contains_expected(token) and not _is_configish_token(token):
                return token
        for match in re.findall(r'"((?:Test|Demo|Acme)[^"]{0,40})"', content):
            token = match.strip()
            if token and not _weak_contains_expected(token):
                return token
        for match in re.findall(r"[\u4e00-\u9fff]{2,20}", content):
            token = match.strip()
            if token and not _weak_contains_expected(token):
                return token
        # Do not invent tokens from config keys or command vocabulary.
    return None


def _basis_entity_focus(basis: str | None, title: str | None = None) -> bool:
    """True when basis/title asks to verify an entity/id, not a status word."""
    blob = f"{basis or ''} {title or ''}"
    # Any stable code-like id already named in the oracle text.
    if re.search(r"\b[A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*\b", blob):
        return True
    if re.search(r"\b[A-Za-z]+_\d+\b", blob):
        return True
    if re.search(r"\b\w+_id\b", blob, flags=re.IGNORECASE):
        return True
    return _word_in(
        blob,
        "request_id",
        "approval_token",
        "approval_id",
        "token value",
        "company name",
        "customer name",
        "identifier",
        "entity id",
    )


def _entity_token_from_basis(basis: str | None, title: str | None = None) -> str | None:
    blob = f"{basis or ''} {title or ''}"
    # Generic stable ids already named in the oracle text (not domain-specific).
    named = re.search(
        r"\b([A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*|[A-Za-z]+_\d+|\d{4,}[A-Za-z0-9_-]*)\b",
        blob,
    )
    if named:
        token = named.group(1)
        if not _weak_contains_expected(token) and token.casefold() not in _STATUS_CONTAINS_WORDS:
            return token
    ticket = re.search(r"\b([A-Za-z]+_?\d{2,})\b", blob)
    if ticket:
        token = ticket.group(1)
        if not _weak_contains_expected(token) and not _is_configish_token(token):
            return token
    for match in re.findall(r"[\u4e00-\u9fff]{2,20}", blob):
        if not _weak_contains_expected(match):
            return match
    quoted = _quoted_hint(basis) or _quoted_hint(title)
    if quoted and quoted.casefold() not in _STATUS_CONTAINS_WORDS:
        return quoted
    return None


def _is_command_verb(text: str) -> bool:
    """True for primary CLI verbs (including hyphen/underscore forms)."""
    if not text or text.startswith("{") or text.startswith("-"):
        return False
    return bool(re.fullmatch(r"[a-z][a-z0-9]*(?:[_-][a-z0-9]+)*", text))


def _literal_from_argv(argv: list | tuple | None) -> str | None:
    """Reuse concrete argv literals already chosen by the planner (IDs, labels)."""
    args = [str(item) for item in (argv or ())]
    ranked: list[str] = []
    for index, text in enumerate(args):
        if not text or text.startswith("{") or text.startswith("-"):
            continue
        # Skip the primary command verb (first bare token).
        if index == 0 and _is_command_verb(text):
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]{2,20}", text):
            ranked.append(text)
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{2,}", text):
            if (
                text.casefold() not in _TOKEN_SKIP
                and text.casefold() not in _STATUS_CONTAINS_WORDS
                and not _is_configish_token(text)
                and not _weak_contains_expected(text)
            ):
                ranked.append(text)
    # Only ID-like / non-English-word literals — never plain args like "abc".
    for text in ranked:
        if (
            re.search(r"\d", text)
            or re.search(r"[A-Z]{2,}", text)
            or re.fullmatch(r"[\u4e00-\u9fff]{2,20}", text)
        ):
            return text
    return None


_DOC_LEAF_SUFFIXES = (
    ".txt",
    ".md",
    ".markdown",
    ".pdf",
    ".docx",
    ".html",
    ".rst",
    ".csv",
    ".json",
)


def _document_leaf_name(token: str | None) -> str | None:
    """Return a document-like leaf name from a path or bare filename."""
    if not isinstance(token, str) or not token.strip():
        return None
    leaf = token.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip()
    leaf = re.sub(r"^\{fixtures\}/", "", leaf, flags=re.I)
    if not leaf or leaf.startswith("{"):
        return None
    lower = leaf.casefold()
    if not any(lower.endswith(suffix) for suffix in _DOC_LEAF_SUFFIXES):
        return None
    if _weak_contains_expected(leaf):
        return None
    return leaf


def _document_leaf_from_evidence(
    *,
    argv: list | tuple | None = None,
    fixtures: list | tuple | None = None,
    basis: str | None = None,
    title: str | None = None,
) -> str | None:
    """Prefer an evidenced document filename for citation oracles."""
    for path in sorted(_fixture_paths(fixtures)):
        leaf = _document_leaf_name(path)
        if leaf:
            return leaf
    for item in argv or ():
        leaf = _document_leaf_name(str(item))
        if leaf:
            return leaf
    for blob in (basis or "", title or ""):
        for match in re.findall(
            r"[A-Za-z0-9._-]+\.(?:txt|md|markdown|pdf|docx|html|rst|csv|json)",
            blob,
            flags=re.I,
        ):
            leaf = _document_leaf_name(match)
            if leaf:
                return leaf
    return None


def _case_argv_tokens(steps: list | tuple | None) -> list[str]:
    """Flatten argv tokens across every step in a case (ingest-then-ask evidence)."""
    tokens: list[str] = []
    if not isinstance(steps, (list, tuple)):
        return tokens
    for step in steps:
        argv = None
        if isinstance(step, dict):
            argv = step.get("argv")
        else:
            argv = getattr(step, "argv", None)
        if isinstance(argv, (list, tuple)):
            tokens.extend(str(item) for item in argv)
    return tokens


def ensure_citation_document_fixture(
    fixtures: list,
    cases: list | tuple | None = None,
) -> list:
    """Ensure a concrete document fixture exists when citation oracles need a leaf.

    Multi-step ask/citation cases often put the filename only on an earlier ingest
    argv or omit fixtures entirely. Seeding ``sample.txt`` keeps citation rewrites
    evidenced without inventing domain vocabulary.
    """
    working = list(fixtures) if isinstance(fixtures, list) else []
    needs = False
    if isinstance(cases, (list, tuple)):
        for case in cases:
            if isinstance(case, dict):
                case_id = case.get("case_id") if isinstance(case.get("case_id"), str) else ""
                title = case.get("title") if isinstance(case.get("title"), str) else None
                steps = case.get("steps") if isinstance(case.get("steps"), list) else []
                expecteds: list[str | None] = []
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    for assertion in step.get("assertions") or []:
                        if isinstance(assertion, dict) and isinstance(
                            assertion.get("expected"), str
                        ):
                            expecteds.append(assertion.get("expected"))
            else:
                case_id = str(getattr(case, "case_id", "") or "")
                title = getattr(case, "title", None)
                expecteds = []
                for step in getattr(case, "steps", ()) or ():
                    for assertion in getattr(step, "assertions", ()) or ():
                        expected = getattr(assertion, "expected", None)
                        if isinstance(expected, str):
                            expecteds.append(expected)
            if any(
                _citation_oracle_focus(
                    case_id=case_id or "case",
                    title=title if isinstance(title, str) else None,
                    basis=None,
                    expected=expected,
                )
                for expected in (expecteds or [None])
            ):
                needs = True
                break
    if not needs:
        return working
    if _document_leaf_from_evidence(fixtures=working) is not None:
        return working
    # Avoid duplicate paths (case-insensitive).
    existing = {str(item.get("path", "")).casefold() for item in working if isinstance(item, dict)}
    if "sample.txt" in existing:
        return working
    working.append(
        {
            "path": "sample.txt",
            "content": (
                "AgentForge local knowledge sample.\n"
                "This document exists so citation oracles can assert [sample.txt].\n"
            ),
        }
    )
    return working


def _bracketed_citation_literal(*blobs: str | None) -> str | None:
    """Reuse an already-written [doc] / [Source: doc] citation from evidence.

    Never reuse meta slots such as ``[filename]`` or ``[Source: filename]`` —
    those are planner templates, not executable oracles (37bf regression).
    """
    skip_inner = {
        "filename",
        "file",
        "path",
        "name",
        "source",
        "sources",
        "document",
        "doc",
    }
    for blob in blobs:
        if not isinstance(blob, str) or "[" not in blob:
            continue
        for inner in re.findall(r"\[([^\[\]]{1,120})\]", blob):
            text = inner.strip()
            if not text:
                continue
            # Heal appends "[normalized …]" onto basis — never treat as citation.
            if _is_heal_annotation_bracket(text):
                continue
            # Reject the whole bracket when it is still a template slot.
            if _is_meta_placeholder_expected(f"[{text}]"):
                continue
            lower = text.casefold()
            if lower in skip_inner:
                continue
            if ":" in text:
                label, _, rest = text.partition(":")
                rest = rest.strip()
                if _is_meta_placeholder_expected(rest) or rest.casefold() in skip_inner:
                    continue
                leaf = _document_leaf_name(rest) or (
                    rest
                    if rest
                    and not _weak_contains_expected(rest)
                    and not _is_meta_placeholder_expected(rest)
                    else None
                )
                if leaf and label.strip().casefold() in {"source", "来源", "file", "doc"}:
                    return f"[{leaf}]"
                if leaf:
                    return (
                        f"[{text.strip()}]"
                        if not _weak_contains_expected(text)
                        and not _is_meta_placeholder_expected(f"[{text}]")
                        else f"[{leaf}]"
                    )
                continue
            leaf = _document_leaf_name(text)
            if leaf:
                return f"[{leaf}]"
            if (
                not _weak_contains_expected(text)
                and not _is_meta_placeholder_expected(text)
                and lower not in skip_inner
            ):
                return f"[{text}]"
    return None


def _preferred_citation_prefix(*texts: str | None) -> str | None:
    """Return ``[Source:`` / ``[来源:`` when evidence demands that citation format."""
    haystack = "\n".join(text for text in texts if isinstance(text, str) and text.strip())
    if not haystack.strip():
        return None
    if re.search(r"\[来源\s*[:：]", haystack):
        return "[来源:"
    if re.search(r"\[source\s*:", haystack, flags=re.I):
        return "[Source:"
    if re.search(r"(?i)source\s*citation|citation.*format|格式的来源|来源提示", haystack):
        if "来源" in haystack and "source" not in haystack.casefold():
            return "[来源:"
        return "[Source:"
    return None


def _bare_filename_bracket_citation(expected: str | None) -> str | None:
    """Leaf name when expected is ``[file.ext]`` without a Source/来源 label (757760)."""
    if not isinstance(expected, str) or not expected.strip():
        return None
    match = re.fullmatch(r"\[([^\[\]]{1,120})\]", expected.strip())
    if not match:
        return None
    inner = match.group(1).strip()
    if not inner:
        return None
    if ":" in inner:
        label, _, _rest = inner.partition(":")
        if label.strip().casefold() in {"source", "来源", "file", "doc"}:
            return None
    leaf = _document_leaf_name(inner)
    if leaf:
        return leaf
    if re.search(r"\.[A-Za-z0-9]{1,8}$", inner):
        return inner
    return None


def _citation_oracle_focus(
    *,
    case_id: str,
    title: str | None,
    basis: str | None,
    expected: str | None,
) -> bool:
    blob = f"{case_id} {title or ''} {basis or ''}".casefold()
    needles = (
        "citation",
        "cite",
        "source",
        "来源",
        "出处",
        "[filename]",
        "[source",
        "with_citation",
        "with_source",
        "ask_with_citation",
        "ask_with_source",
        "load_and_ask",
        "ask_with",
        "带来源",
        "来源提示",
        "引用来源",
        "source citation",
    )
    if any(token in blob for token in needles):
        return True
    if isinstance(expected, str) and _is_meta_placeholder_expected(expected):
        if any(
            token in expected.casefold()
            for token in ("file", "source", "path", "doc")
        ):
            return True
    # Bare [file.ext] on an ask/load_and_ask case is almost always a citation oracle.
    if _bare_filename_bracket_citation(expected) is not None and any(
        token in blob for token in ("ask", "answer", "回答", "问答", "citation", "cite")
    ):
        return True
    # Models often truncate `[sample.txt]` / `[Source: …]` down to a lone bracket.
    if isinstance(expected, str) and expected.strip() in {"[", "]", "[]"}:
        return any(token in blob for token in ("ask", "answer", "回答", "问答", "citation"))
    return False


def _refusal_case_focus(
    *,
    case_id: str | None = None,
    title: str | None = None,
    basis: str | None = None,
) -> bool:
    blob = f"{case_id or ''} {title or ''} {basis or ''}".casefold()
    return any(
        token in blob
        for token in (
            "refusal",
            "refuse",
            "拒答",
            "无法回答",
            "cannot answer",
            "can't answer",
            "unrelated",
            "irrelevant",
            "empty knowledge",
            "no context",
            "ask_unrelated",
            "ask_refusal",
        )
    )


def _refusal_phrase_from_evidence(*texts: str | None) -> str | None:
    """Pick an evidenced refusal substring from criteria/basis/title.

    Prefer long criterion quotes over a bare request token like ``无法回答``
    when both appear (37bf: English criterion vs Chinese demand wording).
    """
    haystack = "\n".join(text for text in texts if isinstance(text, str) and text.strip())
    if not haystack.strip():
        return None
    # Longest / most specific first so short 无法回答 does not win over a full
    # English refusal sentence already present in acceptance criteria.
    candidates = (
        "I cannot answer this question based on the provided context.",
        "I cannot answer this question based on the provided context",
        "cannot answer this question based on the provided context",
        "I cannot answer",
        "无法回答该问题",
        "无法回答",
    )
    for token in candidates:
        if token in haystack or (
            token.isascii() and token.casefold() in haystack.casefold()
        ):
            if token == "cannot answer this question based on the provided context":
                if "I cannot answer this question based on the provided context." in haystack:
                    return "I cannot answer this question based on the provided context."
                if "I cannot answer this question based on the provided context" in haystack:
                    return "I cannot answer this question based on the provided context"
            return token
    quoted = _quoted_hint(haystack)
    if quoted and any(
        token in quoted.casefold()
        for token in ("cannot", "unable", "拒绝", "无法", "refuse", "unrelated")
    ):
        return quoted
    return None


def _env_assignment_literal_from_argv(argv: list | tuple | None) -> str | None:
    """Extract os.environ['X']='value' / ENV=value literals from python -c probes."""
    py_src = _python_c_source(argv)
    if not py_src:
        return None
    match = re.search(
        r"""os\.environ\s*(?:\[['\"][^'\"]+['\"]\]|\.update\([^)]*\))\s*=\s*['\"]([^'\"]+)['\"]""",
        py_src,
    )
    if match and match.group(1).strip():
        return match.group(1).strip()
    match = re.search(
        r"""os\.environ\s*\[['\"][^'\"]+['\"]\]\s*=\s*['\"]([^'\"]+)['\"]""",
        py_src,
    )
    if match and match.group(1).strip():
        return match.group(1).strip()
    match = re.search(
        r"""['\"]([A-Z][A-Z0-9_]*)['\"]\s*:\s*['\"]([^'\"]+)['\"]""",
        py_src,
    )
    if match and match.group(2).strip():
        return match.group(2).strip()
    return None


def _printed_literal_from_python_c(argv: list | tuple | None) -> str | None:
    """First plain print('…') / print(\"…\") literal from a python -c probe."""
    py_src = _python_c_source(argv)
    if not py_src:
        return None
    match = re.search(r"""print\s*\(\s*(['"])([^'"]{3,120})\1\s*\)""", py_src)
    if match and match.group(2).strip():
        text = match.group(2).strip()
        if not _is_meta_placeholder_expected(text) and not _weak_contains_expected(text):
            return text
        if "approval" in text.casefold() or "no " in text.casefold():
            return text
    # Ternary: print('No approval.py found' if …)
    match = re.search(
        r"""print\s*\(\s*(['"])([^'"]{3,120})\1\s+if\b""",
        py_src,
    )
    if match and match.group(2).strip():
        return match.group(2).strip()
    return None


def suggest_contains_expected(
    *,
    case_id: str,
    case_kind: str | None = None,
    assertion_kind: str,
    argv: list | tuple | None = None,
    case_argv: list | tuple | None = None,
    stdin: str | None = None,
    title: str | None = None,
    basis: str | None = None,
    fixtures: list | tuple | None = None,
    expected: str | None = None,
    evidence_texts: list[str] | tuple[str, ...] | None = None,
) -> str | None:
    """Concrete substring when the planner emits a weak contains placeholder.

    Digits like '0'/'1' are valid only for exit_code, never for contains checks.
    Only reuse evidence already present in basis/title/argv/fixtures — never invent
    business-domain vocabulary. Returns None when no safe rewrite exists.
    """
    case_blob = f"{case_id} {case_kind or ''}".casefold()
    title_blob = (title or "").casefold()
    basis_blob = (basis or "").casefold()
    extra_evidence = tuple(
        text for text in (evidence_texts or ()) if isinstance(text, str) and text.strip()
    )
    # Prefer case-wide argv (ingest path on an earlier step) when provided.
    evidence_argv: list[str] = []
    if isinstance(case_argv, (list, tuple)) and case_argv:
        evidence_argv.extend(str(item) for item in case_argv)
    if isinstance(argv, (list, tuple)) and argv:
        evidence_argv.extend(str(item) for item in argv)
    argv_text = " ".join(evidence_argv).casefold()
    is_not = "not_contains" in assertion_kind
    is_stderr = assertion_kind.startswith("stderr")
    entity_focus = _basis_entity_focus(basis, title)
    docs_case = _docs_case_blob(case_id=case_id, case_kind=case_kind, title=title)

    # README/docs cases: evidence from basis/title/case_id only.
    # Never rewrite weak placeholders to fixture ticket IDs like T001.
    if docs_case and not is_not:
        return _docs_evidence_token(
            case_id=case_id,
            title=title,
            basis=basis,
            expected=expected,
        )

    # Help/startup must run before fixture truncation completion — otherwise a
    # weak "t" becomes fixture key "ticket_id" instead of a CLI verb / usage.
    if _is_help_like_step(
        case_id=case_id,
        case_kind=case_kind,
        argv=argv,
        title=title,
        basis=basis,
    ):
        for command in (
            "ingest",
            "triage",
            "draft",
            "batch",
            "approve",
            "export",
            "query",
            "create",
            "update",
            "delete",
        ):
            if command in basis_blob or command in title_blob:
                return "usage" if is_not else command
        if is_stderr:
            # Avoid lone tip words (error/failed) — feasibility fail-closes on them.
            return "usage" if is_not else "unrecognized"
        return "unrecognized" if is_not else "usage"

    # Citation / source proofs: models often emit lone "[" or `[filename]`,
    # or a bare `[file.ext]` when the criterion requires `[Source:` / `[来源:`.
    citation_focus = _citation_oracle_focus(
        case_id=case_id,
        title=title,
        basis=basis,
        expected=expected,
    )
    citation_prefix = _preferred_citation_prefix(
        basis, title, case_id, *extra_evidence
    )
    bare_leaf = _bare_filename_bracket_citation(expected)
    # Bare [file.ext] + criterion [Source:/[来源: is enough even without a
    # citation-ish case_id (757760 load_and_ask_known).
    citation_rewrite = citation_focus or bool(bare_leaf and citation_prefix)
    if (
        not is_not
        and citation_rewrite
        and (
            expected is None
            or _weak_contains_expected(expected)
            or _is_meta_placeholder_expected(expected)
            or bare_leaf is not None
            or (
                isinstance(expected, str)
                and expected.strip() in {"[", "]", "[]", "source", "Source"}
            )
        )
    ):
        if citation_prefix is not None:
            # Prefer the required format prefix; optionally keep an evidenced leaf.
            leaf = bare_leaf or _document_leaf_from_evidence(
                argv=evidence_argv,
                fixtures=fixtures,
                basis=basis,
                title=title,
            )
            if leaf is not None and not _is_meta_placeholder_expected(leaf):
                return f"{citation_prefix} {leaf}]"
            return citation_prefix
        bracketed = _bracketed_citation_literal(basis, title, case_id)
        if bracketed is not None:
            return bracketed
        leaf = _document_leaf_from_evidence(
            argv=evidence_argv,
            fixtures=fixtures,
            basis=basis,
            title=title,
        )
        if leaf is not None:
            return f"[{leaf}]"
        # Lone "[" / "]" / `[filename]` after a citation-focused ask: use the
        # platform sample document leaf when fixtures already include it.
        if (
            isinstance(expected, str)
            and (
                expected.strip() in {"[", "]", "[]", "source", "Source"}
                or _is_meta_placeholder_expected(expected)
            )
        ):
            seeded = _document_leaf_from_evidence(fixtures=fixtures) or "sample.txt"
            return f"[{seeded}]"

    # Refusal / unrelated-ask: never keep pending/meta placeholders.
    if (
        not is_not
        and _refusal_case_focus(case_id=case_id, title=title, basis=basis)
        and (
            expected is None
            or _weak_contains_expected(expected)
            or _is_meta_placeholder_expected(expected)
            or (
                isinstance(expected, str)
                and expected.strip().casefold() in {"pending", "approved", "rejected", "ok"}
            )
        )
    ):
        refusal = _refusal_phrase_from_evidence(basis, title)
        if refusal is not None:
            return refusal
        if "无法回答" in f"{basis or ''}{title or ''}{case_id}":
            return "无法回答"

    # Env-override python -c probes: assert the assigned value, not "hints"/"Config".
    env_literal = _env_assignment_literal_from_argv(argv)
    if (
        not is_not
        and env_literal is not None
        and (
            expected is None
            or _weak_contains_expected(expected)
            or _is_meta_placeholder_expected(expected)
            or (
                isinstance(expected, str)
                and expected.strip().casefold() in {"hints", "config", "value", "override"}
            )
        )
    ):
        return env_literal

    # python -c print('No approval.py found' if …): assert the printed literal.
    printed = _printed_literal_from_python_c(argv)
    if (
        not is_not
        and printed is not None
        and (
            expected is None
            or _weak_contains_expected(expected)
            or _is_meta_placeholder_expected(expected)
            or (
                isinstance(expected, str)
                and expected.strip().casefold() in {"no-gating", "no_gating", "nogating"}
            )
        )
    ):
        return printed

    # Directory / path-error cases: prefer the Chinese 目录 token when evidenced.
    directory_focus = any(
        token in f"{case_blob} {title_blob} {basis_blob} {argv_text}"
        for token in ("directory", "dir", "目录", "文件夹", "is_directory")
    )
    if not is_not and directory_focus:
        haystack = f"{basis or ''}{title or ''}{case_id}"
        for token in ("路径是目录而非文件", "是目录而非文件", "目录而非文件", "目录"):
            if token in haystack:
                return token
        if "目录" in haystack or "directory" in f"{basis_blob} {title_blob}":
            return "目录"

    # Meeting-id identity proofs: prefer full MTG-… literals over tiny counts like "2".
    meeting_focus = any(
        token in f"{case_blob} {title_blob} {basis_blob} {argv_text}"
        for token in ("meeting_id", "meeting-id", "会议编号", "mtg-", "import", "extract")
    )
    if not is_not and meeting_focus:
        for blob in (basis or "", title or "", " ".join(str(x) for x in (argv or ()))):
            match = re.search(r"\b(MTG[-_][A-Za-z0-9][-A-Za-z0-9]*)\b", blob, flags=re.I)
            if match:
                return match.group(1)
        fixture_token = _fixture_business_token(fixtures)
        if isinstance(fixture_token, str) and re.search(
            r"MTG[-_][A-Za-z0-9]", fixture_token, flags=re.I
        ):
            return fixture_token
        for fixture in fixtures or ():
            content = (
                fixture.get("content")
                if isinstance(fixture, dict)
                else getattr(fixture, "content", None)
            )
            if not isinstance(content, str):
                continue
            match = re.search(r"\b(MTG[-_][A-Za-z0-9][-A-Za-z0-9]*)\b", content, flags=re.I)
            if match:
                return match.group(1)

    # README / safety docs that forbid email/IM auto-send must not assert
    # status words like "rejected" (common planner hallucination).
    # Only apply to docs/safety-shaped cases — never rewrite import/directory oracles
    # to "email" just because the user request also bans auto-send.
    absence_docs = (docs_case or any(
        token in f"{case_blob} {title_blob}"
        for token in ("readme", "docs", "safety", "constraint", "文档", "约束")
    )) and any(
        token in f"{basis_blob} {title_blob} {case_blob}"
        for token in (
            "does not connect",
            "no email",
            "no auto",
            "no_email",
            "no_im",
            "email_im",
            "不自动",
            "不连接",
            "不会发送",
            "自动发送",
            "real email",
            "im services",
            "smtp",
        )
    )
    if absence_docs and not is_not:
        for token in (
            "不自动发送",
            "不会自动",
            "不连接",
            "email",
            "smtp",
            "IM",
        ):
            haystack = f"{basis or ''}{title or ''}{case_id}"
            if token.casefold() in haystack.casefold() or (
                not token.isascii() and token in haystack
            ):
                return token
        return "email"

    # Count proofs (e.g. "15 tickets parsed" / "tickets which is 15") must not
    # collapse to a fixture ticket id. Never treat priority labels like "P0 ticket"
    # as a count of zero.
    count_hint = _count_from_basis(basis, title)
    entity_for_count = _entity_token_from_basis(basis, title)
    if (
        not is_not
        and count_hint is not None
        and any(
            token in basis_blob
            for token in ("ticket", "parsed", "ingest", "loaded", "imported", "count", "条")
        )
    ):
        # Membership / identity proofs naming an ID win over a spurious tiny count.
        if (
            isinstance(entity_for_count, str)
            and (
                re.fullmatch(r"[A-Z]{1,5}\d{2,}", entity_for_count)
                or re.fullmatch(r"MTG[-_][A-Za-z0-9][-A-Za-z0-9]*", entity_for_count, flags=re.I)
            )
            and entity_for_count.casefold() in basis_blob
        ):
            return entity_for_count
        # Do not collapse meeting-number proofs to a year fragment / tiny count.
        if meeting_focus and count_hint <= 2:
            return None
        return str(count_hint)

    # Draft CLI with a tautology expected ("ticket"/"draft") should cite the ticket id
    # or a review marker instead of a generic word that almost any output contains.
    if (
        not is_not
        and isinstance(expected, str)
        and expected.strip().casefold() in {"ticket", "draft", "output", "reply", "response"}
        and (
            bool(re.search(r"(?:^|[\s/\\])draft(?:\s|$)", argv_text))
            or "draft" in case_blob
        )
    ):
        for token in (
            "需人工确认",
            "人工审阅",
            "人工确认",
            "needs_manual_confirmation",
        ):
            haystack = f"{basis or ''}{title or ''}"
            if token.casefold() in haystack.casefold() or (
                not token.isascii() and token in haystack
            ):
                return token
        for item in argv or ():
            text = str(item).strip()
            if re.fullmatch(r"[A-Z]{1,5}\d{2,}", text):
                return text

    # Draft/manual-review proofs must not collapse to a ticket id from argv.
    # Scope to the assertion basis, or to a draft CLI step — never rewrite an
    # ingest/triage step just because the case title mentions manual review.
    _review_markers = (
        "manual review",
        "人工审阅",
        "人工确认",
        "审阅提示",
        "needs_manual",
    )
    basis_has_review = any(token in basis_blob for token in _review_markers)
    argv_has_draft_cmd = bool(re.search(r"(?:^|[\s/\\])draft(?:\s|$)", argv_text))
    title_has_review = any(token in title_blob for token in _review_markers)
    if not is_not and (basis_has_review or (title_has_review and argv_has_draft_cmd)):
        for token in (
            "需人工确认",
            "人工审阅",
            "人工确认",
            "needs_manual_confirmation",
            "manual review",
            "review",
        ):
            haystack = f"{basis_blob} {title_blob}" if basis_has_review else basis_blob
            raw_haystack = f"{basis or ''}{title or ''}" if basis_has_review else (basis or "")
            if token.casefold() in haystack or (
                not token.isascii() and token in raw_haystack
            ):
                return "review" if token == "manual review" else token
        if argv_has_draft_cmd or basis_has_review:
            return "需人工确认" if "需人工确认" in f"{basis or ''}{title or ''}" else "review"

    # pytest -v smoke: asserting the word "pytest" proves nothing about pass/fail.
    if (
        not is_not
        and "pytest" in argv_text
        and "pass" in basis_blob
        and (
            expected is None
            or _weak_contains_expected(expected)
            or str(expected).strip().casefold() == "pytest"
        )
    ):
        return "passed"

    # Truncated placeholders (contains AND not_contains): complete from evidence.
    # Models often emit 'e' for error / exception on stdout_not_contains checks.
    if (
        isinstance(expected, str)
        and _weak_contains_expected(expected)
        and len(expected.strip()) <= 2
    ):
        completed = _complete_truncated_literal(
            expected.strip(),
            basis=basis,
            title=title,
            fixtures=None if is_not else fixtures,
            pointer=None,
        )
        if completed and not re.fullmatch(r"[A-Z]{1,5}\d{2,}", completed):
            # Avoid promoting JSON field names (ticket_id) as contains oracles.
            if not (completed.casefold().endswith("_id") or completed.casefold() in {
                "category", "priority", "content", "subject",
            }):
                return completed
        if is_not:
            # Execution-failure vocabulary only when already named in basis/title.
            failure_words = (
                "error",
                "exception",
                "traceback",
                "failed",
                "failure",
                "timeout",
            )
            blob = f"{basis or ''} {title or ''}".casefold()
            weak = expected.strip().casefold()
            for word in failure_words:
                if word in blob and word.startswith(weak):
                    return word
            for word in failure_words:
                if word in blob:
                    return word

    entity = _entity_token_from_basis(basis, title)
    if entity and not is_not:
        # Prefer quoted business words over ticket IDs when both appear in basis.
        quoted_first = _quoted_hint(basis) or _quoted_hint(title)
        if (
            quoted_first
            and quoted_first.casefold() not in _STATUS_CONTAINS_WORDS
            and not re.fullmatch(r"[A-Z]{1,5}\d{2,}", quoted_first)
            and re.fullmatch(r"[A-Z]{1,5}\d{2,}", entity)
        ):
            return quoted_first
        return entity

    quoted = _quoted_hint(basis) or _quoted_hint(title)
    if quoted and not is_not:
        if entity_focus and quoted.casefold() in _STATUS_CONTAINS_WORDS:
            return _fixture_business_token(fixtures)
        return quoted

    argv_literal = _literal_from_argv(argv)
    fixture_token = _fixture_business_token(fixtures)

    # Entity/id proofs: only evidenced argv/fixture tokens, never status words.
    if entity_focus and not is_not:
        return argv_literal or fixture_token

    if _word_in(basis_blob, "passed") or _word_in(case_blob, "pytest", "unit_tests"):
        return "error" if is_not else "passed"

    if _word_in(basis_blob, "success") or _word_in(case_blob, "success", "succeeds"):
        return "error" if is_not else "success"

    # Explicit status/approval scenarios before fixture identity fallbacks.
    if (
        _word_in(basis_blob, "approved", "approve")
        or _word_in(case_blob, "approve", "grant", "with_token")
        or _word_in(title_blob, "approve", "with_token", "with token")
    ) and not _word_in(title_blob, "without approval", "without token"):
        return "pending" if is_not else "approved"

    # Do not invent "pending" for refusal / KB-ask proofs — that is a 37bf FP path.
    if not _refusal_case_focus(case_id=case_id, title=title, basis=basis) and (
        _word_in(basis_blob, "pending")
        or _word_in(case_blob, "pending")
        or _word_in(title_blob, "pending")
        or _word_in(title_blob, "without approval", "without token")
        or (_word_in(case_blob, "query", "create", "update", "mutate") and _word_in(title_blob, "without"))
        or _word_in(case_blob, "create", "query", "update", "mutate")
        or _word_in(title_blob, "create", "query", "update", "mutate")
    ):
        return "approved" if is_not else "pending"

    if _word_in(basis_blob, "rejected", "invalid", "deny", "forbidden") or _word_in(
        case_blob, "reject", "invalid", "deny", "forbidden", "cli_error"
    ) or case_kind == "negative":
        if is_not:
            return "approved"
        return "error" if is_stderr else "rejected"

    # Query/customer identity proofs after status heuristics.
    if _word_in(basis_blob, "customer", "fixture", "company") or _word_in(case_blob, "query", "customer"):
        if fixture_token and not is_not:
            return fixture_token

    if argv_literal and not is_not:
        return argv_literal
    if fixture_token and not is_not:
        return fixture_token

    if _word_in(case_blob, "dialogue", "dialog", "chat", "multi_turn", "conversation", "message") or _word_in(
        title_blob, "dialogue", "dialog", "chat", "multi-turn", "conversation"
    ):
        if is_not:
            return "error"
        return _token_from_text(stdin) or _quoted_hint(title) or _token_from_text(title) or "message"

    if is_stderr:
        return "usage" if is_not else "error"
    # No evidence-backed rewrite — ask the planner to supply a concrete substring.
    return None


_SCRATCH_WRITE_FLAGS = frozenset({
    "--out", "--output", "-o", "--write", "--save", "--save-as",
    "--output-file", "--outfile", "--out-file", "--to", "--dest", "--destination",
    "--report", "--report-file", "--json-out", "--export", "--export-to",
    "--token-file", "--request-id-file", "--approval-token-file",
    # Common persistence CLIs (meeting notes / local stores) treat these as writes.
    "--store", "--db", "--database", "--state-file", "--todos-file", "--todos",
    "--data-file", "--storage",
})
# Knowledge-base path flags: writes on load/ingest producers, reads on ask/chat.
_SCRATCH_KB_PERSIST_FLAGS = frozenset({
    "--kb", "--knowledge-base", "--knowledge_base", "--kb-path", "--kb-file",
    "--kb-out", "--index-path", "--index-file",
})
# Flags that only exist to name an outfile. Inserting these between another
# path-taking persist flag and its value yields illegal ``--kb --out path``.
_SCRATCH_OUT_STYLE_FLAGS = frozenset({
    "--out", "--output", "-o", "--write", "--save", "--save-as",
    "--output-file", "--outfile", "--out-file", "--to", "--dest", "--destination",
    "--report", "--report-file", "--json-out", "--export", "--export-to",
    "--token-file", "--request-id-file", "--approval-token-file",
})
_SCRATCH_PRODUCER_VERBS = frozenset({
    "import",
    "ingest",
    "load",
    "export",
    "save",
    "write",
    "triage",
    "batch",
    "index",
    "build",
    "parse",
    "extract",
    "process",
})
_SCRATCH_READ_FLAGS = frozenset({
    "--input", "--in", "-i", "--from", "--src", "--source", "--read",
    "--workspace", "--workdir", "--work-dir", "--state-dir", "--data-dir",
    "--dir", "--ws", "-w", "--fixtures",
})
_SCRATCH_WORKSPACE_FLAGS = frozenset({
    "--workspace", "--workdir", "--work-dir", "--state-dir", "--data-dir",
    "--dir", "--ws", "-w",
})
_SCRATCH_ARTIFACT_EXTENSIONS = frozenset({
    ".json", ".txt", ".csv", ".md", ".yml", ".yaml", ".out", ".token", ".id",
    ".bin", ".log", ".tsv",
})
# Only clear harness-capture intent — not titles like "triage output json".
_STDOUT_CAPTURE_HINT = re.compile(
    r"(extract|parse|copy|capture)\s+\w*\s*(from\s+)?(stdout|prior output|previous output|previous step)|"
    r"(save|write|copy)\s+\w*\s*(request_id|approval_token|token)\s+(from|to)\s+(stdout|output)|"
    r"copy token from|save request_id from|parse .{0,20} from stdout",
    flags=re.IGNORECASE,
)
_SCRATCH_PATH = re.compile(r"\{scratch\}/([A-Za-z0-9._\-/]+)")
_CHAT_HISTORY_LEAVES = frozenset(
    {
        "history.json",
        "chat_history.json",
        "conversation.json",
        "conversations.json",
    }
)
_CHAT_SESSION_VERBS = frozenset(
    {
        "chat",
        "dialogue",
        "dialog",
        "repl",
        "converse",
        "conversation",
    }
)
_DATA_DIR_FLAGS = frozenset(
    {
        "--data-dir",
        "--workspace",
        "--workdir",
        "--work-dir",
        "--state-dir",
        "--dir",
        "--ws",
        "-w",
    }
)


def _scratch_paths_in_text(text: str) -> set[str]:
    return {match.group(0) for match in _SCRATCH_PATH.finditer(text or "")}


def _is_chat_history_scratch_path(path: str) -> bool:
    """True for chat transcript files under {scratch}/…/history.json etc."""
    if not isinstance(path, str) or not path.startswith("{scratch}/"):
        return False
    leaf = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].casefold()
    return leaf in _CHAT_HISTORY_LEAVES


def _argv_flag_value(argv: list | tuple | None, *flags: str) -> str | None:
    """Return the value bound to the first matching CLI flag in argv."""
    args = [str(item) for item in (argv or ())]
    wanted = {flag.casefold() for flag in flags}
    for index, arg in enumerate(args):
        lowered = arg.casefold()
        if lowered in wanted:
            if index + 1 < len(args):
                return args[index + 1]
            return None
        for flag in flags:
            prefix = f"{flag.casefold()}="
            if lowered.startswith(prefix):
                return arg.split("=", 1)[1]
    return None


def _argv_data_dir(argv: list | tuple | None) -> str | None:
    return _argv_flag_value(argv, *sorted(_DATA_DIR_FLAGS, key=len, reverse=True))


def _is_scratch_workspace_path(path: str, argv: list | tuple | None) -> bool:
    """True for scratch dirs used as workspace/state roots, not artifact files."""
    args = [str(item) for item in (argv or ())]
    for index, arg in enumerate(args):
        lowered = arg.casefold()
        if arg in _SCRATCH_WORKSPACE_FLAGS or lowered in {f.casefold() for f in _SCRATCH_WORKSPACE_FLAGS}:
            if index + 1 < len(args) and args[index + 1] == path:
                return True
        for prefix in ("--workspace=", "--workdir=", "--work-dir=", "--state-dir=",
                       "--data-dir=", "--dir=", "--ws="):
            if lowered.startswith(prefix) and path in arg:
                return True
    if not path.startswith("{scratch}/"):
        return False
    suffix = path[len("{scratch}/"):].rstrip("/")
    leaf = suffix.split("/")[-1] if suffix else ""
    if not leaf:
        return True
    # Extension-less paths (ws, ws_json, data) are workspace roots, not captured files.
    if "." not in leaf:
        return True
    ext = "." + leaf.rsplit(".", 1)[-1].casefold()
    return ext not in _SCRATCH_ARTIFACT_EXTENSIONS


def _is_intentional_missing_scratch_path(path: str) -> bool:
    """True for deliberate absent artifacts (ask against a missing kb file)."""
    if not isinstance(path, str) or not path.startswith("{scratch}/"):
        return False
    leaf = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].casefold()
    stem = leaf.rsplit(".", 1)[0] if "." in leaf else leaf
    compact = stem.replace("-", "").replace("_", "")
    markers = (
        "nonexist",
        "missing",
        "absent",
        "notfound",
        "doesnotexist",
        "nosuch",
        "unknownkb",
        "emptykb",
        "missingkb",
    )
    return any(marker in compact for marker in markers)


def _scratch_paths_requiring_prior_write(argv: list | tuple | None) -> set[str]:
    """Scratch artifact files that must be written before being read."""
    args = [str(item) for item in (argv or ())]
    return {
        path
        for path in _scratch_paths_in_text(" ".join(args))
        if not _is_scratch_workspace_path(path, args)
        and not _is_intentional_missing_scratch_path(path)
    }


def _scratch_paths_written(argv: list | tuple | None) -> set[str]:
    """Paths this step appears to write (flags or trailing scratch artifact)."""
    written: set[str] = set()
    args = [str(item) for item in (argv or ())]
    # python -c probes only print/read; never treat scratch paths inside the
    # source string as --out writers (that false write hid orphan-read bugs).
    if _python_c_source(args):
        return written
    write_flags = {f.casefold() for f in _SCRATCH_WRITE_FLAGS}
    read_flags = {f.casefold() for f in _SCRATCH_READ_FLAGS}
    for index, arg in enumerate(args):
        lowered = arg.casefold()
        flag = None
        value = None
        if arg in _SCRATCH_WRITE_FLAGS or lowered in write_flags:
            flag = arg
            if index + 1 < len(args):
                value = args[index + 1]
        else:
            for prefix in (
                "--out=", "--output=", "--output-file=", "--outfile=", "--out-file=",
                "--write=", "--save=", "--save-as=", "--to=", "--dest=", "--destination=",
                "--report=", "--report-file=", "--json-out=", "--export=", "--export-to=",
                "--token-file=", "--request-id-file=", "--approval-token-file=",
                "--store=", "--db=", "--database=", "--state-file=", "--todos-file=",
                "--todos=", "--data-file=", "--storage=",
            ):
                if lowered.startswith(prefix):
                    flag = prefix.rstrip("=")
                    value = arg.split("=", 1)[1]
                    break
        if flag and value:
            written.update(
                path
                for path in _scratch_paths_in_text(value)
                if not _is_scratch_workspace_path(path, args)
                and not _is_intentional_missing_scratch_path(path)
            )
    # Common CLI shapes that write a scratch artifact in THIS step:
    #   cmd <input-path> {scratch}/report.json
    #   cmd {scratch}/report.json   (outfile only; not id/token inputs)
    if args:
        last = args[-1]
        trailing = {
            path
            for path in _scratch_paths_in_text(last)
            if not _is_scratch_workspace_path(path, args)
        }
        if trailing:
            prev = args[-2].casefold() if len(args) >= 2 else ""
            prev_is_read_flag = prev in read_flags or any(
                prev.startswith(f"{flag}=") for flag in read_flags if flag.startswith("--")
            )
            id_like = any(
                re.search(r"(request_id|approval_token|(^|/)token\.|(^|/)cid\.)", path, flags=re.I)
                for path in trailing
            )
            bare_paths = [
                item for item in args
                if item and not item.startswith("-") and not _is_command_verb(item)
            ]
            prev_looks_like_path = bool(
                prev.startswith("{fixtures}")
                or prev.startswith("{scratch}")
                or "/" in prev
                or "\\" in prev
                or re.search(r"\.[A-Za-z0-9]{1,8}$", prev)
            )
            if not prev_is_read_flag and not id_like and (
                prev_looks_like_path or len(bare_paths) >= 1 and not id_like
            ):
                # cmd + trailing outfile, or cmd + input + outfile.
                if prev_looks_like_path or len(bare_paths) == 1:
                    written.update(trailing)
    # chat --data-dir {scratch}/data implicitly persists history.json there.
    # Do not force load/ingest to invent --out history.json for that contract.
    verb = _argv_primary_verb(args)
    if verb in _CHAT_SESSION_VERBS:
        data_dir = _argv_data_dir(args)
        if isinstance(data_dir, str) and data_dir.startswith("{scratch}/"):
            root = data_dir.rstrip("/")
            for leaf in _CHAT_HISTORY_LEAVES:
                written.add(f"{root}/{leaf}")
    # load/ingest --kb {scratch}/kb.json persists the knowledge base at that path.
    # ask/interactive --kb only reads it — never treat those as writers.
    if verb in _SCRATCH_PRODUCER_VERBS:
        for kb_flag in sorted(_SCRATCH_KB_PERSIST_FLAGS, key=len, reverse=True):
            value = _argv_flag_value(args, kb_flag)
            if not isinstance(value, str) or not value.strip():
                continue
            written.update(
                path
                for path in _scratch_paths_in_text(value)
                if not _is_scratch_workspace_path(path, args)
                and not _is_intentional_missing_scratch_path(path)
            )
    return written


def _fixture_seeded_ids(fixtures: list | tuple | None) -> set[str]:
    cleaned: set[str] = set()
    if not fixtures:
        return cleaned
    for fixture in fixtures:
        content = fixture.get("content") if isinstance(fixture, dict) else getattr(fixture, "content", None)
        if not isinstance(content, str):
            continue
        for match in re.findall(
            r"\b(?:TICKET\d+|REQ[-_A-Za-z0-9]+|req_[A-Za-z0-9_-]+|tok_[A-Za-z0-9_-]+)\b",
            content,
        ):
            cleaned.add(match)
        for match in re.findall(
            r'(?i)"(?:id|request_id|ticket_id|token|approval_token)"\s*:\s*"([^"]{2,80})"',
            content,
        ):
            cleaned.add(match.strip())
    return cleaned


def _oracle_basis_mismatch_issue(
    *,
    case_id: str,
    step_index: int,
    assertion,
) -> str | None:
    kind = getattr(assertion, "kind", None)
    if kind not in {
        "stdout_contains",
        "stdout_not_contains",
        "stderr_contains",
        "stderr_not_contains",
    }:
        return None
    expected = getattr(assertion, "expected", None)
    if not isinstance(expected, str) or not expected.strip():
        return None
    basis = getattr(assertion, "basis", None)
    if not _basis_entity_focus(basis):
        return None
    if expected.strip().casefold() not in _STATUS_CONTAINS_WORDS:
        return None
    entity = _entity_token_from_basis(basis) or "the entity named in basis"
    return (
        f"{case_id} step {step_index}: {kind} expected={expected!r} conflicts with basis "
        f"(entity/id proof). Use fixture literal {entity!r} or json_equals/json_exists; "
        "do not use status words like pending/approved for entity checks."
    )


def _stdout_capture_issue(*, case_id: str, step_index: int, text: str) -> str | None:
    if not text or not _STDOUT_CAPTURE_HINT.search(text):
        return None
    return (
        f"{case_id} step {step_index}: acceptance harness cannot extract values from stdout. "
        "Use fixture-seeded IDs, or make the CLI write {{scratch}}/... via --out/--output "
        "and read that same path in a later step."
    )


def acceptance_case_feasibility_issues(
    cases,
    *,
    fixtures: list | tuple | None = None,
    request: str | None = None,
    criteria: list | tuple | None = None,
) -> list[str]:
    """Return release-blocking oracle issues for a sequence of acceptance cases."""
    issues: list[str] = []
    seeded_ids = _fixture_seeded_ids(fixtures)
    criteria_text = " ".join(str(item) for item in (criteria or ()) if item)
    mockable_required = _llm_must_be_mockable(request, criteria_text)
    for case in cases:
        runner_steps = [
            step_index
            for step_index, step in enumerate(case.steps, 1)
            if _is_engineering_suite_acceptance_case(
                case_id=getattr(case, "case_id", None),
                title=getattr(case, "title", None),
                argv=getattr(step, "argv", None),
            )
        ]
        if runner_steps or _is_engineering_suite_acceptance_case(
            case_id=getattr(case, "case_id", None),
            title=getattr(case, "title", None),
            argv=None,
        ):
            issues.append(
                f"{case.case_id}: acceptance must not re-run pytest/unittest "
                f"(steps {runner_steps or 'case identity'}). Engineering tests are gated in "
                "testing_and_repair; keep acceptance on product CLI behavior only. "
                "Delete this case."
            )
        import_probe_steps = [
            step_index
            for step_index, step in enumerate(case.steps, 1)
            if _is_static_import_probe_case(
                case_id=getattr(case, "case_id", None),
                title=getattr(case, "title", None),
                argv=getattr(step, "argv", None),
            )
        ]
        if import_probe_steps or _is_static_import_probe_case(
            case_id=getattr(case, "case_id", None),
            title=getattr(case, "title", None),
            argv=None,
        ):
            issues.append(
                f"{case.case_id}: acceptance must not white-box probe sys.modules / "
                f"heavy-ML imports (steps {import_probe_steps or 'case identity'}). "
                "Static dependency bans are engineering_suite_only — delete this case."
            )
        for step_index, step in enumerate(case.steps, 1):
            argv_list = [str(item) for item in (getattr(step, "argv", None) or ())]
            if mockable_required and any(
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=\S+", item) for item in argv_list
            ):
                issues.append(
                    f"{case.case_id} step {step_index}: argv contains KEY=VALUE env "
                    "assignments (e.g. MOCK_LLM=1), which the harness treats as CLI "
                    "arguments. Use requires_model=true (platform ModelGateway mock) "
                    "or an application flag such as --mock-llm — never KEY=VALUE argv."
                )
            needs_gateway = _argv_suggests_embedding_or_rag_cli(
                case_id=case.case_id,
                title=getattr(case, "title", None),
                argv=argv_list,
            ) or (
                mockable_required
                and _argv_suggests_llm_cli(
                    case_id=case.case_id,
                    title=getattr(case, "title", None),
                    argv=argv_list,
                )
            )
            if needs_gateway and (
                not case.requires_model and not _argv_has_llm_mock_flag(argv_list)
            ):
                if _argv_suggests_embedding_or_rag_cli(
                    case_id=case.case_id,
                    title=getattr(case, "title", None),
                    argv=argv_list,
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: KB-QA load/ask/interactive "
                        "(or ingest/index) CLI needs embeddings via the platform "
                        "ModelGateway. Set requires_model=true, or pass --mock-llm "
                        "for an app-local offline path."
                    )
                else:
                    issues.append(
                        f"{case.case_id} step {step_index}: CLI appears to invoke an LLM "
                        "(draft/batch/--model) while the requirement demands mockable "
                        "LLM calls. Set requires_model=true so the platform ModelGateway "
                        "provides the mock, or pass --mock-llm for an app-local offline path."
                    )
        # requires_model=true is the preferred mockable path (gateway), not a conflict.
        if _docs_case_blob(
            case_id=case.case_id,
            case_kind=getattr(case, "kind", None),
            title=getattr(case, "title", None),
        ):
            argv_all = " ".join(
                str(item)
                for step in case.steps
                for item in (getattr(step, "argv", None) or ())
            ).casefold()
            reads_readme = "readme" in argv_all or any(
                "readme" in str(getattr(step, "stdin", "") or "").casefold()
                for step in case.steps
            )
            help_only = "--help" in argv_all and not reads_readme
            if help_only:
                issues.append(
                    f"{case.case_id}: documentation case only runs CLI --help; it does not "
                    "read README.md. Print README contents (e.g. python -c open('README.md')) "
                    "and assert install/run/constraint keywords from the requirement."
                )
        written_scratch: set[str] = set()
        for step_index, step in enumerate(case.steps, 1):
            argv = getattr(step, "argv", None)
            argv_list = [str(item) for item in (argv or ())]
            argv_text = " ".join(argv_list)
            # Whitespace-only tokens are as useless as a truly empty argv,
            # unless this case intentionally runs the entrypoint with no args
            # (no-subcommand / missing-required-args negative proofs).
            if not argv_list or not any(item.strip() for item in argv_list):
                if not _allows_empty_entrypoint_argv(
                    case_id=getattr(case, "case_id", None),
                    title=getattr(case, "title", None),
                    criterion_indices=getattr(case, "criterion_indices", None),
                    criteria=criteria,
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: argv is empty so the harness "
                        "cannot launch a command. Bind a real CLI invocation, or for docs "
                        "cases use a fixture verify script / python -c that prints README.md. "
                        "Empty argv is only allowed for no-subcommand / missing-args proofs."
                    )
            abbrev = argv_has_cli_subcommand_abbreviation(argv_list)
            if abbrev is not None:
                issues.append(
                    f"{case.case_id} step {step_index}: argv starts with single-letter "
                    f"{argv_list[0]!r}; argparse does not accept abbreviations by default. "
                    f"Use the full subcommand {abbrev!r} (e.g. load/ask/interactive)."
                )
            fixture_paths = _fixture_paths(fixtures)
            fixture_by_path = _fixture_content_by_path(fixtures)
            for arg in argv_list:
                if (
                    arg.startswith("{fixtures}")
                    or arg.startswith("{scratch}")
                    or arg.startswith("-")
                ):
                    # Still validate PDF text when the step loads a fixture PDF.
                    if arg.startswith("{fixtures}/") and arg.casefold().endswith(".pdf"):
                        leaf = arg[len("{fixtures}/") :].replace("\\", "/")
                        content = fixture_by_path.get(leaf.casefold())
                        if content is not None and not _pdf_has_extractable_text(content):
                            issues.append(
                                f"{case.case_id} step {step_index}: PDF fixture {leaf!r} "
                                "has no extractable text stream. Load proofs that assert "
                                "chunks/indexing will fail — seed a PDF with visible text "
                                "(BT/Tj), not a structural-only skeleton."
                            )
                    continue
                norm = arg.replace("\\", "/").lstrip("./")
                if norm in fixture_paths:
                    issues.append(
                        f"{case.case_id} step {step_index}: argv cites fixture path "
                        f"{arg!r} without {{fixtures}}/ prefix. Fixtures are mounted "
                        "read-only at /fixtures; rewrite to "
                        f"{{fixtures}}/{norm}."
                    )
            basis_blob = " ".join(
                str(getattr(assertion, "basis", "") or "")
                for assertion in getattr(step, "assertions", ())
            )
            title = getattr(case, "title", None)
            capture_issue = _stdout_capture_issue(
                case_id=case.case_id,
                step_index=step_index,
                text=f"{title or ''} {basis_blob} {argv_text}",
            )
            if capture_issue:
                issues.append(capture_issue)

            referenced = _scratch_paths_requiring_prior_write(argv)
            newly_written = _scratch_paths_written(argv)
            # Only artifact files (e.g. {scratch}/token.txt) require a prior write.
            # Workspace roots like {scratch}/ws or {scratch}/ws_json are allowed.
            unread = referenced - written_scratch - newly_written
            for path in sorted(unread):
                issues.append(
                    f"{case.case_id} step {step_index}: references {path} but no earlier step "
                    "writes it via --out/--output/{{scratch}} write flags, and the harness "
                    "cannot capture stdout into files. Seed IDs in fixtures or write "
                    "{scratch} explicitly before reading."
                )
            written_scratch.update(newly_written)

            for assertion in step.assertions:
                if assertion.kind not in OBJECTIVE_ASSERTION_KINDS:
                    issues.append(
                        f"{case.case_id} step {step_index}: "
                        f"assertion kind={assertion.kind!r} is not objectively executable; "
                        "provide objective execution evidence."
                    )
                mismatch = _oracle_basis_mismatch_issue(
                    case_id=case.case_id,
                    step_index=step_index,
                    assertion=assertion,
                )
                if mismatch:
                    issues.append(mismatch)
                if (
                    assertion.kind
                    in {
                        "stdout_contains",
                        "stderr_contains",
                    }
                    and isinstance(assertion.expected, str)
                    and _is_generic_tip_contains_expected(assertion.expected)
                ):
                    tip = _preferred_failure_tip_from_text(
                        getattr(assertion, "basis", None),
                        getattr(case, "title", None),
                    )
                    if tip is None:
                        issues.append(
                            f"{case.case_id} step {step_index}: {assertion.kind} "
                            f"expected={assertion.expected!r} is a brittle tip/status "
                            "word; use a longer concrete phrase evidenced in basis "
                            "(e.g. 无法连接) or json_*/exit_code — never lone "
                            "错误/失败/error/failed."
                        )
                    else:
                        issues.append(
                            f"{case.case_id} step {step_index}: {assertion.kind} "
                            f"expected={assertion.expected!r} is a brittle tip/status "
                            f"word; replace with {tip!r} (or another concrete phrase)."
                        )
                if assertion.kind in {
                    "stdout_contains",
                    "stdout_not_contains",
                    "stderr_contains",
                    "stderr_not_contains",
                }:
                    docs_case = _docs_case_blob(
                        case_id=case.case_id,
                        case_kind=getattr(case, "kind", None),
                        title=getattr(case, "title", None),
                    )
                    ticket_like = bool(
                        isinstance(assertion.expected, str)
                        and re.fullmatch(r"[A-Z]{1,5}\d{2,}", assertion.expected.strip())
                    )
                    # Digit "0"/"1" is usually an exit_code leak, but a basis that
                    # literally claims that many tickets makes it a valid count oracle.
                    count_hint = _count_from_basis(
                        str(getattr(assertion, "basis", "") or ""),
                        str(getattr(case, "title", "") or ""),
                    )
                    count_digit_ok = bool(
                        isinstance(assertion.expected, str)
                        and assertion.expected.strip().isdigit()
                        and count_hint is not None
                        and int(assertion.expected.strip()) == count_hint
                        and any(
                            token in str(getattr(assertion, "basis", "") or "").casefold()
                            for token in (
                                "ticket",
                                "parsed",
                                "ingest",
                                "loaded",
                                "imported",
                                "count",
                                "条",
                            )
                        )
                    )
                    weak_or_docs_ticket = (
                        (
                            _weak_contains_expected(assertion.expected)
                            and not count_digit_ok
                        )
                        or (docs_case and ticket_like)
                    )
                    if weak_or_docs_ticket:
                        suggestion = suggest_contains_expected(
                            case_id=case.case_id,
                            case_kind=getattr(case, "kind", None),
                            assertion_kind=assertion.kind,
                            argv=argv,
                            case_argv=_case_argv_tokens(getattr(case, "steps", None)),
                            stdin=getattr(step, "stdin", None),
                            title=getattr(case, "title", None),
                            basis=getattr(assertion, "basis", None),
                            fixtures=fixtures,
                            expected=assertion.expected
                            if isinstance(assertion.expected, str)
                            else None,
                            evidence_texts=(criteria_text, request or ""),
                        )
                        if suggestion is None:
                            issues.append(
                                f"{case.case_id} step {step_index}: "
                                f"{assertion.kind} expected={assertion.expected!r} is a weak "
                                "placeholder and no safe rewrite is available; provide a concrete "
                                "fixture/business substring (never invent status words like pending)."
                            )
                        else:
                            label = (
                                "docs case asserting a ticket id"
                                if docs_case and ticket_like
                                else "a weak placeholder"
                            )
                            issues.append(
                                f"{case.case_id} step {step_index}: "
                                f"{assertion.kind} expected={assertion.expected!r} is {label}; "
                                f"replace with {suggestion!r} (or another concrete business word); "
                                "never use exit_code digits like '0'/'1' for contains checks."
                            )
                    # 757760: bare [file.ext] when criteria require [Source:/[来源:.
                    bare_leaf = _bare_filename_bracket_citation(
                        assertion.expected
                        if isinstance(assertion.expected, str)
                        else None
                    )
                    citation_prefix = _preferred_citation_prefix(
                        getattr(assertion, "basis", None),
                        getattr(case, "title", None),
                        getattr(case, "case_id", None),
                        criteria_text,
                        request,
                    )
                    if (
                        assertion.kind
                        in {
                            "stdout_contains",
                            "stderr_contains",
                        }
                        and bare_leaf
                        and citation_prefix
                        and _citation_oracle_focus(
                            case_id=str(getattr(case, "case_id", "") or ""),
                            title=getattr(case, "title", None),
                            basis=getattr(assertion, "basis", None),
                            expected=assertion.expected
                            if isinstance(assertion.expected, str)
                            else None,
                        )
                    ):
                        issues.append(
                            f"{case.case_id} step {step_index}: {assertion.kind} "
                            f"expected={assertion.expected!r} is a bare filename bracket; "
                            f"criterion requires format prefix {citation_prefix!r} "
                            f"(e.g. '{citation_prefix} {bare_leaf}]')."
                        )
                if assertion.kind == "json_equals" and _json_equals_expected_unusable(
                    assertion.expected,
                    pointer=getattr(assertion, "pointer", None),
                    basis=getattr(assertion, "basis", None),
                ):
                    suggestion = suggest_json_equals_expected(
                        case_id=case.case_id,
                        case_kind=getattr(case, "kind", None),
                        argv=argv,
                        title=getattr(case, "title", None),
                        basis=getattr(assertion, "basis", None),
                        fixtures=fixtures,
                        pointer=getattr(assertion, "pointer", None),
                        expected=assertion.expected,
                    )
                    decoded = _decoded_json_equals_value(assertion.expected)
                    shown = decoded if isinstance(decoded, str) else assertion.expected
                    if suggestion is None:
                        issues.append(
                            f"{case.case_id} step {step_index}: "
                            f"json_equals expected={shown!r} is unusable for pointer "
                            f"{getattr(assertion, 'pointer', None)!r}; use a full fixture/"
                            "basis string literal (never exit_code digits 0/1 or truncated "
                            "prefixes like 'r'/'P')."
                        )
                    else:
                        issues.append(
                            f"{case.case_id} step {step_index}: "
                            f"json_equals expected={shown!r} is unusable for pointer "
                            f"{getattr(assertion, 'pointer', None)!r}; replace with "
                            f"{suggestion!r} (full fixture/business literal)."
                        )
                # 47612: json_exists '/0' cannot prove index_status: success on load.
                if (
                    assertion.kind == "json_exists"
                    and str(getattr(assertion, "pointer", None) or "")
                    in {"/0", "0", "/"}
                ):
                    evidence = (
                        f"{getattr(assertion, 'basis', None) or ''} "
                        f"{getattr(case, 'title', None) or ''} {case.case_id}"
                    ).casefold()
                    argv_blob = " ".join(str(x) for x in argv_list).casefold()
                    load_focus = any(
                        token in f"{case.case_id} {getattr(case, 'title', None) or ''} {argv_blob}".casefold()
                        for token in ("load", "ingest", "index")
                    )
                    if load_focus and any(
                        token in evidence
                        for token in ("index_status", "ingestion_status", "success")
                    ):
                        issues.append(
                            f"{case.case_id} step {step_index}: json_exists pointer="
                            f"{getattr(assertion, 'pointer', None)!r} cannot prove "
                            "index_status: success; use stdout_contains "
                            "'index_status: success' (text CLI) or a real JSON "
                            "document pointer when stdout is JSON."
                        )
                # python -c stdout probes must match json_equals value shape.
                if assertion.kind == "json_equals":
                    py_src = _python_c_source(argv_list)
                    pointer = getattr(assertion, "pointer", None)
                    is_root = pointer is None or pointer == ""
                    decoded = _decoded_json_equals_value(
                        assertion.expected
                        if isinstance(assertion.expected, str)
                        else None
                    )
                    basis = getattr(assertion, "basis", None)
                    if py_src and is_root:
                        if (
                            _python_c_prints_json_bool(py_src)
                            or _python_c_prints_python_bool_literal(py_src)
                        ) and decoded is not True:
                            issues.append(
                                f"{case.case_id} step {step_index}: python -c prints "
                                "true/false but json_equals expected="
                                f"{assertion.expected!r}; use true when the predicate holds."
                            )
                        elif re.search(r"print\s*\(\s*len\s*\(", py_src):
                            count = _count_from_basis(
                                basis,
                                getattr(case, "title", None),
                            )
                            if count is not None and decoded != count:
                                issues.append(
                                    f"{case.case_id} step {step_index}: python -c prints "
                                    f"len(...) but json_equals expected={assertion.expected!r}; "
                                    f"use {json.dumps(count)} for the ticket count."
                                )
                        elif (
                            _python_c_prints_category_priority_object(py_src)
                            and not isinstance(decoded, dict)
                        ):
                            obj = _category_priority_object_from_evidence(
                                basis,
                                getattr(case, "title", None),
                            )
                            hint = f" replace with {obj}" if obj else ""
                            issues.append(
                                f"{case.case_id} step {step_index}: python -c prints a "
                                "json.dumps object but json_equals expected is "
                                f"{assertion.expected!r} (not an object).{hint}"
                            )
                        if _python_c_prints_python_bool_literal(py_src):
                            issues.append(
                                f"{case.case_id} step {step_index}: python -c prints "
                                "Python True/False (invalid JSON). Use "
                                "print(json.dumps(bool(...))) or print('true' if ... else 'false') "
                                "and json_equals expected true."
                            )
                if (
                    assertion.kind == "stdout_contains"
                    and _is_help_like_step(
                        case_id=case.case_id,
                        case_kind=getattr(case, "kind", None),
                        argv=argv_list,
                        title=getattr(case, "title", None),
                        basis=getattr(assertion, "basis", None),
                    )
                    and isinstance(assertion.expected, str)
                    and (
                        assertion.expected.casefold().endswith("_id")
                        or re.fullmatch(r"[A-Z]{1,5}\d{2,}", assertion.expected.strip())
                    )
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: help/startup stdout_contains "
                        f"expected={assertion.expected!r} is a field/ticket id; assert a "
                        "subcommand name from the basis (ingest/triage/draft/batch) or 'usage'."
                    )
                if (
                    assertion.kind == "stdout_contains"
                    and isinstance(assertion.expected, str)
                    and assertion.expected.strip().casefold() == "pytest"
                    and "pytest" in argv_text.casefold()
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: stdout_contains expected='pytest' "
                        "only echoes the runner name; assert a result token such as 'passed'."
                    )
                basis_text = str(getattr(assertion, "basis", "") or "")
                if (
                    assertion.kind == "stdout_contains"
                    and isinstance(assertion.expected, str)
                    and any(
                        token in basis_text.casefold()
                        for token in (
                            "manual review",
                            "人工审阅",
                            "人工确认",
                            "审阅提示",
                            "needs_manual",
                        )
                    )
                    and re.fullmatch(r"[A-Z]{1,5}\d{2,}", assertion.expected.strip())
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: draft/manual-review stdout_contains "
                        f"expected={assertion.expected!r} is only a ticket id; assert the review "
                        "prompt text (e.g. 人工审阅 / needs_manual_confirmation)."
                    )
                count_hint = _count_from_basis(
                    basis_text,
                    str(getattr(case, "title", "") or ""),
                )
                if (
                    assertion.kind == "stdout_contains"
                    and isinstance(assertion.expected, str)
                    and re.fullmatch(r"[A-Z]{1,5}\d{2,}", assertion.expected.strip())
                    and count_hint is not None
                    and any(
                        token in basis_text.casefold()
                        for token in (
                            "ticket",
                            "parsed",
                            "ingest",
                            "loaded",
                            "imported",
                            "count",
                        )
                    )
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: stdout_contains "
                        f"expected={assertion.expected!r} is only a ticket id; basis claims "
                        f"{count_hint} tickets — assert '{count_hint}' (or json_equals on the store)."
                    )
                if (
                    assertion.kind == "stdout_contains"
                    and isinstance(assertion.expected, str)
                    and assertion.expected.strip().casefold()
                    in {"rejected", "approved", "pending"}
                    and any(
                        token in f"{basis_text} {case.case_id}".casefold()
                        for token in (
                            "email",
                            "smtp",
                            "readme",
                            "邮件",
                            "im",
                            "不连接",
                            "自动发送",
                        )
                    )
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: docs/safety stdout_contains "
                        f"expected={assertion.expected!r} is a status word; assert a concrete "
                        "constraint token from the requirement (e.g. email / 不自动发送)."
                    )
                if (
                    assertion.kind in {"stdout_not_contains", "stderr_not_contains"}
                    and isinstance(assertion.expected, str)
                    and assertion.expected.strip().casefold()
                    in {
                        "any",
                        "the",
                        "a",
                        "an",
                        "or",
                        "and",
                        "to",
                        "of",
                        "is",
                        "in",
                        "for",
                        "with",
                    }
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: {assertion.kind} "
                        f"expected={assertion.expected!r} is an English stopword and will "
                        "false-fail on normal prose. Assert a concrete forbidden token "
                        "(e.g. approve / approval_token / 审批导出)."
                    )
                if assertion.kind == "json_equals":
                    pointer_blob = str(getattr(assertion, "pointer", "") or "").casefold()
                    decoded = _decoded_json_equals_value(
                        assertion.expected
                        if isinstance(assertion.expected, str)
                        else None
                    )
                    if (
                        "category" in pointer_blob
                        and "category_counts" not in pointer_blob
                        and isinstance(decoded, str)
                        and decoded.casefold() in _NON_CATEGORY_LABEL_WORDS
                    ):
                        label = _category_label_from_evidence(
                            basis_text,
                            str(getattr(case, "title", "") or ""),
                        )
                        hint = f" Use {label!r}." if label else ""
                        issues.append(
                            f"{case.case_id} step {step_index}: json_equals pointer "
                            f"{getattr(assertion, 'pointer', '')!r} expected={assertion.expected!r} "
                            f"is prose, not a taxonomy label.{hint}"
                        )
                    if (
                        "category_counts" in pointer_blob
                        and isinstance(decoded, str)
                    ):
                        count = _numeric_count_from_basis(
                            basis_text,
                            str(getattr(case, "title", "") or ""),
                        )
                        hint = f" Use {count}." if count is not None else " Use an integer count."
                        issues.append(
                            f"{case.case_id} step {step_index}: json_equals pointer "
                            f"{getattr(assertion, 'pointer', '')!r} expected a numeric count, "
                            f"got string {assertion.expected!r}. {hint}"
                        )
                if assertion.kind == "json_number_close":
                    target = _numeric_count_from_basis(
                        basis_text,
                        str(getattr(case, "title", "") or ""),
                    )
                    try:
                        current = float(
                            json.loads(str(assertion.expected).strip())
                            if isinstance(assertion.expected, str)
                            else assertion.expected
                        )
                    except (TypeError, ValueError, json.JSONDecodeError):
                        current = None
                    if (
                        target is not None
                        and current is not None
                        and abs(current - target) > max(target * 0.5, 3)
                    ):
                        issues.append(
                            f"{case.case_id} step {step_index}: json_number_close "
                            f"expected={assertion.expected!r} is far from the basis range "
                            f"(about {target}). Use expected={target} with a tight tolerance."
                        )
            if argv_list and argv_list[0].casefold() in {
                "cat",
                "ls",
                "dir",
                "type",
                "cmd",
                "bash",
                "sh",
                "powershell",
                "pwsh",
            }:
                issues.append(
                    f"{case.case_id} step {step_index}: argv starts with shell utility "
                    f"{argv_list[0]!r}. Use the planned entrypoint or "
                    "`python -c` to read files (e.g. open('README.md'))."
                )
            py_src = _python_c_source(argv_list)
            mutated_configs = _python_c_project_config_write_paths(py_src)
            if mutated_configs:
                issues.append(
                    f"{case.case_id} step {step_index}: python -c writes project config "
                    f"{mutated_configs} in-place. Write the mutated copy under {{scratch}}/ "
                    "and pass --config/--rules/--policy to the CLI instead; never overwrite "
                    "repo config files during acceptance."
                )
            has_json_assert = any(
                getattr(a, "kind", "").startswith("json_") for a in step.assertions
            )
            # Harness json_* reads stdout only. Require a JSON stdout proof only for
            # .json scratch writes — token/text files (e.g. approval_token.txt) must not
            # be forced through json_exists just because the title contains "file".
            json_written = {
                path for path in newly_written if path.casefold().endswith(".json")
            }
            if json_written and not has_json_assert:
                later_proves = False
                for later in case.steps[step_index:]:
                    later_argv = " ".join(
                        str(item) for item in (getattr(later, "argv", None) or ())
                    )
                    if not any(path in later_argv for path in json_written):
                        continue
                    if any(
                        getattr(assertion, "kind", "").startswith("json_")
                        for assertion in getattr(later, "assertions", ())
                    ):
                        later_proves = True
                        break
                if not later_proves:
                    issues.append(
                        f"{case.case_id} step {step_index}: writes {{scratch}} JSON via --out/--output "
                        "but assertions never check JSON content. json_* oracles read stdout only: "
                        "either print the same JSON to stdout in this step, or add a follow-up step "
                        "that reads the scratch file to stdout and assert json_exists/json_equals."
                    )
            substantive = [a for a in step.assertions if a.kind != "exit_code"]
            if case.requires_model and not substantive:
                issues.append(
                    f"{case.case_id} step {step_index}: requires_model cases need at least one "
                    "objective outcome assertion beyond exit_code."
                )

            # Dynamic id args without fixture seeding or scratch binding.
            for arg in argv_list:
                if arg.startswith("{") or arg.startswith("-"):
                    continue
                if arg in seeded_ids:
                    continue
                if re.fullmatch(r"(?:req_|request_|tok_|token_)[A-Za-z0-9_-]+", arg) or re.fullmatch(
                    r"[0-9a-f]{8,}", arg, flags=re.IGNORECASE
                ):
                    issues.append(
                        f"{case.case_id} step {step_index}: argv uses dynamic id {arg!r} without "
                        "fixture seeding or a prior {{scratch}} write. Seed the id in fixtures "
                        "or have an earlier step write {{scratch}} via --out/--output."
                    )

        # Two+ distinct --config/--rules runs must prove the post-change outcome.
        # Independent review rejects cases that only re-run triage and assert "triage".
        config_runs: list[tuple[int, str]] = []
        for step_index, step in enumerate(case.steps, 1):
            argv_list = [str(item) for item in (getattr(step, "argv", None) or ())]
            for index, arg in enumerate(argv_list):
                if arg in {"--config", "--rules", "--policy"} and index + 1 < len(argv_list):
                    config_runs.append((step_index, argv_list[index + 1]))
                    break
        distinct_configs = {path for _, path in config_runs}
        if len(distinct_configs) >= 2:
            last_config_step = max(step_index for step_index, _ in config_runs)

            def _proves_config_outcome(step) -> bool:
                argv_blob = " ".join(
                    str(item) for item in (getattr(step, "argv", None) or ())
                ).casefold()
                for assertion in getattr(step, "assertions", ()) or ():
                    kind = getattr(assertion, "kind", "")
                    expected = getattr(assertion, "expected", None)
                    if kind == "json_equals":
                        return True
                    if kind == "json_exists" and (
                        "python" in argv_blob or ".json" in argv_blob
                    ):
                        return True
                    if kind == "stdout_contains" and isinstance(expected, str):
                        token = expected.strip().casefold()
                        if token and token not in {
                            "triage",
                            "batch",
                            "ok",
                            "success",
                            "done",
                            "complete",
                        }:
                            if any(
                                marker in argv_blob
                                for marker in (
                                    "python",
                                    "category",
                                    "priority",
                                    "triage_results",
                                    ".json",
                                )
                            ):
                                return True
                return False

            if not any(
                _proves_config_outcome(step)
                for step in case.steps[last_config_step - 1 :]
            ):
                issues.append(
                    f"{case.case_id}: uses multiple config files ({sorted(distinct_configs)}) "
                    f"but after step {last_config_step} never proves the changed classification "
                    "(add a python -c / json_equals step that reads the post-change result file)."
                )
    return issues


def acceptance_feasibility_issues(
    plan: "AcceptancePlan",
    *,
    request: str | None = None,
) -> list[str]:
    """Return release-blocking design issues for an acceptance plan."""
    issues = acceptance_case_feasibility_issues(
        plan.draft.cases,
        fixtures=plan.draft.fixtures,
        request=request,
        criteria=plan.criteria,
    )
    # Lazy import: design-contract module depends on helpers from this file.
    from backend.app.schemas.acceptance_design_contract import (
        acceptance_design_contract_issues,
    )

    for item in acceptance_design_contract_issues(plan, request=request):
        if item not in issues:
            issues.append(item)
    return issues


def feasibility_repair_instruction(issues: list[str]) -> str:
    """Fixed repair template for local feasibility failures."""
    joined = "\n".join(f"- {item}" for item in issues[:24])
    return (
        "Fix these acceptance feasibility issues before independent review:\n"
        f"{joined}\n"
        "Rewrite weak contains AND json_equals string expected values using ONLY evidence "
        "already present in this draft: quoted text in basis/title, literal IDs in argv, "
        "or fixture contents. Do not invent business vocabulary that is not evidenced. "
        "Single-character / digit / truncated placeholders (c, r, P, T, 0, 1, punctuation) "
        "are forbidden for both contains and json_equals string oracles. "
        "For json_equals, expected must be full JSON text of a complete value "
        '(e.g. "\\"refund\\"" or "\\"P0\\"", never "\\"r\\"" or "\\"P\\""). '
        "README/docs cases must assert install/run keywords from the requirement "
        "(e.g. ollama, pytest, CSV path), not ticket IDs like T001. "
        "If a step WRITES {{scratch}}/file.json, put that path in THIS step argv with "
        "--out/--output/--output-file (or as the trailing outfile argument). "
        "Only later steps that READ a previously written artifact need a prior write. "
        "Cases are isolated: do not assume another batch/case already created "
        "{{scratch}}/todos.json. A legal shape is "
        "argv=[\"import\",\"{fixtures}/sample.txt\",\"--out\",\"{scratch}/todos.json\"] "
        "then a python -c read-back of that same path. "
        "Never overwrite repo config files (config/*.yaml) inside python -c: write a "
        "mutated copy under {{scratch}}/ and invoke the CLI with --config/--rules/--policy. "
        "CRITICAL: json_* assertions read STDOUT only, never scratch files. After a write "
        "step with --out {{scratch}}/out.json, either (a) also print that JSON on stdout in "
        "the same step and assert json_exists, OR (b) add a follow-up step such as "
        "argv=[\"python\",\"-c\",\"print(open('{scratch}/out.json',encoding='utf-8').read())\"] "
        "with exit_code=0 and json_exists pointer=\"\". "
        "When a follow-up uses python -c print(json.dumps({{'category':..., 'priority':...}})), "
        "json_equals expected at pointer \"\" MUST be that object "
        '(e.g. {{\\"category\\":\\"refund\\",\\"priority\\":\\"P0\\"}}), never a subject keyword. '
        "print(len(data)) requires a numeric expected matching the ticket count; "
        "print('true' if ... else 'false') requires expected true/false. "
        "Help/startup stdout_contains must assert subcommand names (ingest/triage/...) or "
        "usage — never ticket_id / T001. "
        "If the requirement/criteria demand mockable LLM calls, prefer requires_model=true "
        "on draft/batch/--model CLI cases so the platform ModelGateway supplies the mock "
        "(still assert objective draft outcomes). Alternatively pass --mock-llm with "
        "requires_model=false. Never put KEY=VALUE env assignments in argv. "
        "Do not describe extracting request_id/token from stdout — harness cannot do that. "
        "Prefer checking stdout_contains/json_* on the command's own stdout in the same step. "
        "Never use status words as expected when basis asks for entity/id proofs. "
        "Never use lone tip words 错误/失败/error/failed as stdout_contains expected; "
        "prefer a longer evidenced phrase such as 无法连接, or rely on exit_code. "
        "Never include pytest/unittest discover cases in acceptance — delete them; "
        "engineering suite green is enforced earlier in testing_and_repair. "
        "{scratch}/workspace-style dirs without file extensions are allowed."
    )


def _scratch_json_readback_step(target: str, *, timeout_seconds: int = 60) -> dict:
    return {
        "argv": [
            "python",
            "-c",
            f"print(open('{target}', encoding='utf-8').read())",
        ],
        "stdin": "",
        "timeout_seconds": timeout_seconds,
        "assertions": [
            {
                "kind": "exit_code",
                "expected": "0",
                "basis": f"Reading {target} back to stdout must succeed.",
            },
            {
                "kind": "json_exists",
                "pointer": "",
                "basis": (
                    f"Scratch artifact {target} must contain parseable JSON "
                    "[normalized scratch json proof]."
                ),
            },
        ],
    }


def _step_has_text_oracle(assertions: list | None) -> bool:
    """True when the step already has a non-blank stdout/stderr contains oracle."""
    for item in assertions or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind not in {
            "stdout_contains",
            "stdout_not_contains",
            "stderr_contains",
            "stderr_not_contains",
        }:
            continue
        expected = item.get("expected")
        if isinstance(expected, str) and expected.strip():
            return True
    return False


def _python_c_emits_json_stdout(py_src: str | None) -> bool:
    """True when a python -c probe is intended to print JSON on stdout."""
    if not isinstance(py_src, str) or not py_src.strip():
        return False
    if "json.dumps" in py_src or re.search(r"print\s*\(\s*json\.", py_src):
        return True
    # print(open(...json...).read()) / print(Path(...).read_text()) of a JSON artifact.
    if re.search(
        r"print\s*\(\s*(?:open|Path)\s*\([^)]*(?:\.json|encoding)[^)]*\)[^)]*\.read",
        py_src,
    ):
        return True
    if re.search(r"print\s*\(\s*open\s*\([^)]+\)\.read\s*\(\s*\)\s*\)", py_src):
        return True
    return False


def _drop_conflicting_json_on_text_probes(steps: list) -> list:
    """Remove json_* oracles from python -c steps that prove via plain-text stdout.

    Models (and earlier normalize) sometimes attach json_exists to a probe that
    prints CATEGORY_IS_OTHER / similar tokens. Harness json_* cannot parse that.
    """
    fixed: list = []
    for step in steps:
        if not isinstance(step, dict):
            fixed.append(step)
            continue
        argv = step.get("argv") if isinstance(step.get("argv"), list) else []
        assertions = step.get("assertions") if isinstance(step.get("assertions"), list) else []
        py_src = _python_c_source(argv)
        if not (
            py_src
            and not _python_c_emits_json_stdout(py_src)
            and _step_has_text_oracle(assertions)
        ):
            fixed.append(step)
            continue
        kept = [
            item
            for item in assertions
            if not (
                isinstance(item, dict)
                and isinstance(item.get("kind"), str)
                and item["kind"].startswith("json_")
            )
        ]
        if len(kept) == len(assertions):
            fixed.append(step)
            continue
        step_data = dict(step)
        step_data["assertions"] = kept
        fixed.append(step_data)
    return fixed


def _relocate_json_oracles_off_scratch_writes(steps: list) -> list:
    """Move json_* assertions off file-write steps onto a stdout read-back step.

    Harness json_* reads stdout only. Models often put ``--out {scratch}/x.json``
    and ``json_exists`` on the same step; that only works if the CLI also prints
    JSON. Prefer a dedicated read-back when step budget allows.
    """
    if not isinstance(steps, list) or not steps:
        return steps
    # Count how many write steps need relocation.
    relocate: list[tuple[int, str, int, list]] = []
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        argv = step.get("argv") if isinstance(step.get("argv"), list) else []
        assertions = step.get("assertions") if isinstance(step.get("assertions"), list) else []
        py_src = _python_c_source(argv)
        if py_src and _python_c_emits_json_stdout(py_src):
            continue
        written = sorted(_scratch_paths_written(argv))
        if not written:
            continue
        json_assertions = [
            item
            for item in assertions
            if isinstance(item, dict)
            and isinstance(item.get("kind"), str)
            and item["kind"].startswith("json_")
        ]
        if not json_assertions:
            continue
        target = next(
            (path for path in written if path.casefold().endswith(".json")),
            written[0],
        )
        timeout = int(step.get("timeout_seconds") or 60)
        relocate.append((index, target, timeout, json_assertions))
    if not relocate:
        return steps
    if len(steps) + len(relocate) > 4:
        # No budget to split — leave as-is; feasibility/review will surface risk.
        return steps
    relocate_map = {
        index: (target, timeout, json_assertions)
        for index, target, timeout, json_assertions in relocate
    }
    new_steps: list = []
    for index, step in enumerate(steps):
        if index not in relocate_map or not isinstance(step, dict):
            new_steps.append(step)
            continue
        target, timeout, json_assertions = relocate_map[index]
        step_data = dict(step)
        kept = [
            item
            for item in (step_data.get("assertions") or [])
            if not (
                isinstance(item, dict)
                and isinstance(item.get("kind"), str)
                and item["kind"].startswith("json_")
            )
        ]
        if not any(
            isinstance(item, dict) and item.get("kind") != "exit_code" for item in kept
        ):
            # Keep a non-tautology companion so the write step still has 2 assertions.
            kept.append(
                {
                    "kind": "stdout_not_contains",
                    "expected": "Traceback",
                    "basis": (
                        f"Write to {target} must finish without a Python traceback "
                        "before scratch JSON read-back [normalized scratch write split]."
                    ),
                }
            )
        step_data["assertions"] = kept
        new_steps.append(step_data)
        readback = _scratch_json_readback_step(target, timeout_seconds=timeout)
        # Preserve richer pointers/expectations from the original json_* oracles.
        readback_assertions = [
            {
                "kind": "exit_code",
                "expected": "0",
                "basis": f"Reading {target} back to stdout must succeed.",
            }
        ]
        for item in json_assertions:
            assertion = dict(item)
            basis = assertion.get("basis")
            if isinstance(basis, str) and basis.strip():
                assertion["basis"] = (
                    f"{basis.rstrip()} [normalized scratch json read-back]."
                )
            else:
                assertion["basis"] = (
                    f"Scratch artifact {target} must satisfy JSON oracle "
                    "[normalized scratch json read-back]."
                )
            readback_assertions.append(assertion)
        readback["assertions"] = readback_assertions
        new_steps.append(readback)
    return new_steps


def _argv_skips_launcher_token(text: str) -> bool:
    """Skip interpreter / entrypoint path tokens when scanning for CLI verbs."""
    if not text or text.startswith("-") or text.startswith("{"):
        return True
    lowered = text.casefold()
    if lowered in {"python", "python.exe"} or lowered.endswith("python") or lowered.endswith(
        "python.exe"
    ):
        return True
    # Models often illegally prefix argv with main.py / src/app.py.
    if lowered.endswith(".py") or "/" in text or "\\" in text:
        return True
    return False


def _argv_primary_verb(argv: list | tuple | None) -> str | None:
    for item in argv or ():
        text = str(item)
        if _argv_skips_launcher_token(text):
            continue
        if text == "-c":
            return None
        if _is_command_verb(text):
            return text.casefold().replace("-", "_").split("_")[0]
        # Keep scanning: entrypoint-like tokens already skipped above.
    return None


def _argv_looks_like_scratch_producer(argv: list | tuple | None) -> bool:
    """True for CLI verbs that typically materialize persisted artifacts."""
    if _python_c_source(argv):
        return False
    verb = _argv_primary_verb(argv)
    if verb in _SCRATCH_PRODUCER_VERBS:
        return True
    # Fall back: verb may appear after launcher noise (python main.py import …).
    for item in argv or ():
        text = str(item)
        if _argv_skips_launcher_token(text) or text == "-c":
            continue
        if not _is_command_verb(text):
            continue
        token = text.casefold().replace("-", "_").split("_")[0]
        if token in _SCRATCH_PRODUCER_VERBS:
            return True
    return False

def _ensure_argv_writes_scratch(argv: list[str], path: str) -> list[str]:
    """Make argv declare an explicit scratch write for path (prefer --out)."""
    if path in _scratch_paths_written(argv):
        return list(argv)
    args = [str(item) for item in argv]
    write_flags = {flag.casefold() for flag in _SCRATCH_WRITE_FLAGS}
    kb_flags = {flag.casefold() for flag in _SCRATCH_KB_PERSIST_FLAGS}
    bound_flags = write_flags | kb_flags
    out_style = {flag.casefold() for flag in _SCRATCH_OUT_STYLE_FLAGS}
    for index, arg in enumerate(args):
        if arg != path:
            continue
        prev = args[index - 1].casefold() if index > 0 else ""
        if prev in bound_flags or any(
            prev.startswith(f"{flag.casefold()}=")
            for flag in (_SCRATCH_WRITE_FLAGS | _SCRATCH_KB_PERSIST_FLAGS)
        ):
            return args
        # Never insert --out between a non-out path flag and its value;
        # prefer appending a trailing --out binding instead.
        if prev.startswith("--") and prev not in out_style:
            return args + ["--out", path]
        # Bare positional scratch path → make the write flag explicit.
        return args[:index] + ["--out", path] + args[index + 1 :]
    return args + ["--out", path]


def heal_stolen_path_flag_out_glitch(
    argv: list | tuple | None,
) -> list[str] | None:
    """Collapse ``--kb --out {scratch}/x`` into ``--kb {scratch}/x``.

    Older scratch-write heals inserted ``--out`` before an existing path value,
    stealing it from persist flags such as ``--kb``. Models also copy that
    illegal shape into fresh drafts.
    """
    if not isinstance(argv, (list, tuple)) or len(argv) < 3:
        return None
    out_style = {item.casefold() for item in _SCRATCH_OUT_STYLE_FLAGS}
    persist_flags = {
        flag.casefold()
        for flag in (_SCRATCH_WRITE_FLAGS | _SCRATCH_KB_PERSIST_FLAGS)
        if flag.casefold() not in out_style
    }
    out_flags = {flag.casefold() for flag in _SCRATCH_OUT_STYLE_FLAGS}
    args = [str(item) for item in argv]
    cleaned: list[str] = []
    changed = False
    index = 0
    while index < len(args):
        current = args[index].casefold()
        if (
            current in persist_flags
            and index + 2 < len(args)
            and args[index + 1].casefold() in out_flags
        ):
            value = args[index + 2]
            looks_like_path = (
                value.startswith("{scratch}")
                or value.startswith("{fixtures}")
                or "/" in value
                or "\\" in value
                or bool(re.search(r"\.[A-Za-z0-9]{1,8}$", value))
            )
            if looks_like_path and not value.startswith("-"):
                cleaned.append(args[index])
                cleaned.append(value)
                index += 3
                changed = True
                continue
        cleaned.append(args[index])
        index += 1
    return cleaned if changed else None


def _allows_empty_entrypoint_argv(
    *,
    case_id: str | None = None,
    title: str | None = None,
    criterion_indices: list | tuple | None = None,
    criteria: list | tuple | None = None,
) -> bool:
    """True when empty argv means 'run entrypoint with no subcommand/args'."""
    blob = f"{case_id or ''} {title or ''}".casefold()
    identity_markers = (
        "no_subcommand",
        "no-subcommand",
        "without_subcommand",
        "missing_subcommand",
        "no_args",
        "no-args",
        "without_args",
        "empty_argv",
        "empty-argv",
        "无子命令",
        "没有子命令",
        "缺少子命令",
        "不带子命令",
    )
    if any(marker in blob for marker in identity_markers):
        return True
    criterion_texts: list[str] = []
    if isinstance(criteria, (list, tuple)):
        for item in criteria:
            if isinstance(item, str) and item.strip():
                criterion_texts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    criterion_texts.append(text)
    selected: list[str] = []
    if isinstance(criterion_indices, (list, tuple)) and criterion_texts:
        for raw in criterion_indices:
            try:
                index = int(raw)
            except (TypeError, ValueError):
                continue
            if 1 <= index <= len(criterion_texts):
                selected.append(criterion_texts[index - 1])
    crit_blob = " ".join(selected).casefold()
    return any(
        marker in crit_blob
        for marker in (
            "no subcommand",
            "without a subcommand",
            "without subcommand",
            "with no subcommand",
            "no arguments",
            "without arguments",
            "无子命令",
            "没有子命令",
            "缺少子命令",
        )
    )


def heal_fake_no_subcommand_argv(
    argv: list | tuple | None,
    *,
    case_id: str | None = None,
    title: str | None = None,
    criterion_indices: list | tuple | None = None,
    criteria: list | tuple | None = None,
) -> list[str] | None:
    """Rewrite python -c entrypoint fakes into empty argv for no-subcommand proofs.

    Harness launches the planned entrypoint; ``python -c`` that resets
    ``sys.argv=['main.py']`` never exercises the real CLI argparse path.
    """
    if not isinstance(argv, (list, tuple)):
        return None
    args = [str(item) for item in argv]
    if not args:
        return None
    src = _python_c_source(args)
    if not isinstance(src, str) or not src.strip():
        return None
    resets_argv = bool(
        re.search(
            r"sys\.argv\s*=\s*\[\s*['\"][^'\"]+\.py['\"]\s*\]",
            src,
        )
    )
    calls_main_without_cli = bool(
        "sys.argv" in src
        and re.search(r"\bmain\s*\(", src)
        and not re.search(
            r"\b(load|ask|ingest|import|chat|interactive)\b",
            src,
        )
    )
    if not resets_argv and not calls_main_without_cli:
        return None
    if not _allows_empty_entrypoint_argv(
        case_id=case_id,
        title=title,
        criterion_indices=criterion_indices,
        criteria=criteria,
    ):
        # Obvious sys.argv=['main.py'] fakes never work under the harness.
        if not resets_argv:
            return None
    return []


def _strip_out_flags_for_paths(argv: list[str], paths: set[str]) -> list[str]:
    """Remove --out/--output bindings whose value is one of *paths*."""
    if not argv or not paths:
        return list(argv)
    targets = {path.casefold() for path in paths}
    write_flags = {"--out", "--output", "--outfile", "--out-file", "--output-file"}
    cleaned: list[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        lowered = arg.casefold()
        if lowered in write_flags and index + 1 < len(argv):
            value = argv[index + 1]
            value_paths = {path.casefold() for path in _scratch_paths_in_text(value)}
            if value_paths & targets or value.casefold() in targets:
                index += 2
                continue
        skipped = False
        for flag in write_flags:
            prefix = f"{flag}="
            if lowered.startswith(prefix):
                value = arg.split("=", 1)[1]
                value_paths = {path.casefold() for path in _scratch_paths_in_text(value)}
                if value_paths & targets or value.casefold() in targets:
                    skipped = True
                    break
        if skipped:
            index += 1
            continue
        cleaned.append(arg)
        index += 1
    return cleaned


def heal_strip_bogus_chat_history_out_flags(steps: list) -> list:
    """Remove illegal ``load/ingest --out history.json`` bindings.

    Reviewers correctly reject load CLIs that do not accept --out. Chat history
    files are persisted by the chat step via --data-dir, not by load.
    """
    if not isinstance(steps, list) or not steps:
        return steps
    working: list = []
    for step in steps:
        if not isinstance(step, dict):
            working.append(step)
            continue
        item = dict(step)
        argv = item.get("argv") if isinstance(item.get("argv"), list) else None
        if not argv:
            working.append(item)
            continue
        verb = _argv_primary_verb(argv)
        if verb in _CHAT_SESSION_VERBS:
            working.append(item)
            continue
        history_outs = {
            path
            for path in _scratch_paths_written(argv)
            if _is_chat_history_scratch_path(path)
        }
        # Also catch --out values even when workspace heuristics skipped them.
        args = [str(arg) for arg in argv]
        for index, arg in enumerate(args):
            lowered = arg.casefold()
            if lowered in {"--out", "--output", "--outfile", "--out-file", "--output-file"}:
                if index + 1 < len(args) and _is_chat_history_scratch_path(args[index + 1]):
                    history_outs.add(args[index + 1])
            for flag in ("--out=", "--output=", "--outfile=", "--out-file=", "--output-file="):
                if lowered.startswith(flag):
                    value = arg.split("=", 1)[1]
                    if _is_chat_history_scratch_path(value):
                        history_outs.add(value)
        if not history_outs:
            working.append(item)
            continue
        stripped = _strip_out_flags_for_paths(args, history_outs)
        if stripped != args:
            item["argv"] = stripped
        working.append(item)
    return working


def heal_bare_scratch_artifact_reads(steps: list) -> list:
    """Inject explicit --out writes when steps read {scratch} artifacts too early.

    Models often assume import/ingest creates a workspace file that is somehow the
    same as {scratch}/todos.json. The harness only sees /scratch when argv says
    so — heal producer steps with --out before feasibility rejects the draft.
    """
    if not isinstance(steps, list) or not steps:
        return steps
    working: list = []
    for step in steps:
        if isinstance(step, dict):
            item = dict(step)
            if isinstance(item.get("argv"), list):
                item["argv"] = [str(arg) for arg in item["argv"]]
            working.append(item)
        else:
            working.append(step)

    for _ in range(4):
        mutated = False
        written: set[str] = set()
        for index, step in enumerate(working):
            if not isinstance(step, dict):
                continue
            argv = step.get("argv") if isinstance(step.get("argv"), list) else []
            if not argv:
                continue
            referenced = _scratch_paths_requiring_prior_write(argv)
            newly_written = _scratch_paths_written(argv)
            unread = referenced - written - newly_written
            if unread and _argv_looks_like_scratch_producer(argv):
                updated = list(argv)
                for path in sorted(unread):
                    # Never bolt --out history.json onto load/ingest producers.
                    if _is_chat_history_scratch_path(path):
                        continue
                    updated = _ensure_argv_writes_scratch(updated, path)
                if updated != argv:
                    step["argv"] = updated
                    argv = updated
                    newly_written = _scratch_paths_written(argv)
                    unread = referenced - written - newly_written
                    mutated = True
            if unread:
                for path in sorted(unread):
                    if _is_chat_history_scratch_path(path):
                        # Prefer an existing chat --data-dir writer over load --out.
                        continue
                    for prior_index in range(index):
                        prior = working[prior_index]
                        if not isinstance(prior, dict):
                            continue
                        prior_argv = (
                            prior.get("argv")
                            if isinstance(prior.get("argv"), list)
                            else []
                        )
                        if not _argv_looks_like_scratch_producer(prior_argv):
                            continue
                        updated = _ensure_argv_writes_scratch(list(prior_argv), path)
                        if updated != list(prior_argv):
                            prior["argv"] = updated
                            mutated = True
                            break
            # Recompute writes for this step after possible self-heal.
            argv = step.get("argv") if isinstance(step.get("argv"), list) else argv
            written.update(_scratch_paths_written(argv))
        if not mutated:
            break
    return working


def _fixture_input_for_scratch_producer(fixtures: list | tuple | None) -> str | None:
    """Pick a read-only fixture path for a synthesized import/ingest producer step."""
    if not fixtures:
        return None
    paths: list[str] = []
    for item in fixtures:
        if isinstance(item, dict):
            path = item.get("path")
        else:
            path = getattr(item, "path", None)
        if not isinstance(path, str) or not path.strip():
            continue
        normalized = path.replace("\\", "/").lstrip("./")
        if normalized:
            paths.append(normalized)
    if not paths:
        return None
    preferred = (".txt", ".md", ".markdown", ".json", ".csv")
    for ext in preferred:
        for path in paths:
            if path.casefold().endswith(ext):
                return "{fixtures}/" + path
    return "{fixtures}/" + paths[0]


_HEALED_SCRATCH_SEED_PATH = "healed_scratch_seed.txt"
_HEALED_SCRATCH_SEED_CONTENT = (
    "会议编号：MTG-2024-001\n"
    "日期：2024-01-15\n"
    "参会人：张三, 李四\n"
    "待办：整理会议纪要并确认跟进\n"
)


def _ensure_scratch_seed_fixture(fixtures: list) -> str:
    """Return {fixtures}/… for a producer step, appending a minimal seed if needed.

    Batch planners often emit orphan {scratch} reads with an empty fixtures array
    (samples only exist in the future project tree). Without a seed fixture,
    heal_orphan cannot synthesize a same-case import --out writer.
    """
    existing = _fixture_input_for_scratch_producer(fixtures)
    if existing is not None:
        return existing
    used = {
        str(
            (item.get("path") if isinstance(item, dict) else getattr(item, "path", ""))
            or ""
        )
        .replace("\\", "/")
        .lstrip("./")
        .casefold()
        for item in fixtures
    }
    path = _HEALED_SCRATCH_SEED_PATH
    if path.casefold() in used:
        stem = 1
        while f"healed_scratch_seed_{stem}.txt".casefold() in used:
            stem += 1
        path = f"healed_scratch_seed_{stem}.txt"
    fixtures.append({"path": path, "content": _HEALED_SCRATCH_SEED_CONTENT})
    return "{fixtures}/" + path


def _scratch_producer_verb_hint(case_id: str | None, title: str | None) -> str:
    blob = f"{case_id or ''} {title or ''}".casefold()
    for verb in ("import", "ingest", "load", "extract", "parse", "index", "build"):
        if verb in blob:
            return verb
    return "import"


def _orphan_scratch_paths(steps: list) -> set[str]:
    written: set[str] = set()
    orphan: set[str] = set()
    for step in steps:
        if not isinstance(step, dict):
            continue
        argv = step.get("argv") if isinstance(step.get("argv"), list) else []
        if not argv:
            continue
        referenced = _scratch_paths_requiring_prior_write(argv)
        newly_written = _scratch_paths_written(argv)
        orphan |= referenced - written - newly_written
        written |= newly_written
    return orphan


def heal_orphan_scratch_artifact_reads(
    steps: list,
    *,
    fixtures: list | tuple | None = None,
    case_id: str | None = None,
    title: str | None = None,
) -> list:
    """Prepend an import/ingest --out step when a case only reads {scratch} artifacts.

    Batch planners often emit a lone python -c read of {scratch}/todos.json, assuming
    an earlier batch/case already persisted state. Cases are isolated — synthesize a
    same-case producer from fixtures when possible. When fixtures are empty, append a
    minimal seed fixture (mutates a list ``fixtures`` when provided).
    """
    working = heal_strip_bogus_chat_history_out_flags(steps)
    working = heal_bare_scratch_artifact_reads(working)
    orphan = _orphan_scratch_paths(working)
    if not orphan:
        return working
    # Chat --data-dir already accounts for history.json; never synthesize
    # load --out history.json for leftover history orphans when a chat step exists.
    has_chat = any(
        isinstance(step, dict)
        and _argv_primary_verb(
            step.get("argv") if isinstance(step.get("argv"), list) else []
        )
        in _CHAT_SESSION_VERBS
        for step in working
    )
    if has_chat:
        orphan = {path for path in orphan if not _is_chat_history_scratch_path(path)}
        if not orphan:
            return working
    fixture_bucket: list
    if isinstance(fixtures, list):
        fixture_bucket = fixtures
    elif fixtures:
        fixture_bucket = [
            item
            if isinstance(item, dict)
            else {
                "path": getattr(item, "path", ""),
                "content": getattr(item, "content", ""),
            }
            for item in fixtures
        ]
    else:
        fixture_bucket = []
    # Prefer attaching --out onto an existing producer instead of growing past 4 steps.
    non_history = [path for path in sorted(orphan) if not _is_chat_history_scratch_path(path)]
    if not non_history:
        # Do not invent load --out history.json; leave for planner repair.
        return working
    target = next(
        (path for path in non_history if path.casefold().endswith(".json")),
        non_history[0],
    )
    for step in working:
        if not isinstance(step, dict):
            continue
        argv = step.get("argv") if isinstance(step.get("argv"), list) else []
        if not _argv_looks_like_scratch_producer(argv):
            continue
        if _argv_primary_verb(argv) in _CHAT_SESSION_VERBS:
            continue
        updated = _ensure_argv_writes_scratch(list(argv), target)
        if updated != list(argv):
            step["argv"] = updated
            return heal_bare_scratch_artifact_reads(working)
    fixture_input = _ensure_scratch_seed_fixture(fixture_bucket)
    verb = _scratch_producer_verb_hint(case_id, title)
    timeout = 60
    for step in working:
        if isinstance(step, dict) and isinstance(step.get("timeout_seconds"), int):
            timeout = int(step["timeout_seconds"])
            break
    producer = {
        "argv": [verb, fixture_input, "--out", target],
        "stdin": "",
        "timeout_seconds": timeout,
        "assertions": [
            {
                "kind": "exit_code",
                "expected": "0",
                "basis": (
                    f"{verb} must write {target} before scratch read-back "
                    "[healed orphan scratch producer]."
                ),
            },
            {
                "kind": "stdout_not_contains",
                "expected": "Traceback",
                "basis": (
                    f"{verb} writing {target} must finish without a Python traceback "
                    "[healed orphan scratch producer]."
                ),
            },
        ],
    }
    # Step budget is max 4. When full, drop leading orphan reads to make room
    # for a same-case --out producer (keeps the last proof/read step).
    if len(working) >= 4:
        retained = [step for step in working if isinstance(step, dict)][-3:]
        return heal_bare_scratch_artifact_reads([producer, *retained][:4])
    return heal_bare_scratch_artifact_reads([producer, *working])

def _step_is_dispensable_for_json_proof(step: dict | None) -> bool:
    """True when a step can be dropped to free budget for a scratch JSON read-back."""
    if not isinstance(step, dict):
        return False
    assertions = step.get("assertions") if isinstance(step.get("assertions"), list) else []
    kinds = [
        item.get("kind")
        for item in assertions
        if isinstance(item, dict) and isinstance(item.get("kind"), str)
    ]
    if not kinds or "exit_code" not in kinds:
        return False
    companions = [kind for kind in kinds if kind != "exit_code"]
    if companions and set(companions) <= {"stdout_not_contains", "stderr_not_contains"}:
        return True
    argv = step.get("argv") if isinstance(step.get("argv"), list) else []
    py_src = _python_c_source(argv)
    if py_src and "print('seeded')" in py_src.replace('"', "'"):
        return True
    return False


def _dedupe_scratch_out_flags(argv: list | None) -> list[str] | None:
    """Keep the first --out/--output binding for each distinct scratch path."""
    if not isinstance(argv, list) or not argv:
        return None
    write_flags = {flag.casefold() for flag in _SCRATCH_WRITE_FLAGS}
    args = [str(item) for item in argv]
    cleaned: list[str] = []
    seen_targets: set[str] = set()
    changed = False
    index = 0
    while index < len(args):
        token = args[index]
        lower = token.casefold()
        if lower in write_flags and index + 1 < len(args):
            target = args[index + 1]
            if target in seen_targets:
                changed = True
                index += 2
                continue
            seen_targets.add(target)
            cleaned.extend([token, target])
            index += 2
            continue
        inline_handled = False
        for flag in _SCRATCH_WRITE_FLAGS:
            prefix = f"{flag.casefold()}="
            if not lower.startswith(prefix):
                continue
            target = token.split("=", 1)[1]
            if target in seen_targets:
                changed = True
            else:
                seen_targets.add(target)
                cleaned.append(token)
            index += 1
            inline_handled = True
            break
        if inline_handled:
            continue
        cleaned.append(token)
        index += 1
    return cleaned if changed else None


def ensure_scratch_json_proof_steps(
    cases: list,
    *,
    fixtures: list | tuple | None = None,
) -> tuple[list, list]:
    """Heal scratch write/read shapes and append stdout read-back when needed.

    Returns ``(cases, fixtures)``. Fixtures may gain a minimal seed file when an
    orphan {scratch} read had no samples to drive a synthesized import --out step.

    Adaptive harness fix: models often add --out {scratch}/file.json after review
    feedback but forget that json_* oracles only see stdout. Prefer a follow-up
    python -c read-back. When the 4-step budget is full, drop dispensable companion
    steps first; only as a last resort attach json_exists on the writer itself.

    Skip when a python -c probe already proves the outcome with a text oracle and
    does not print JSON — embedded scratch paths are intermediate artifacts.
    """
    fixture_list: list = []
    if isinstance(fixtures, list):
        fixture_list = fixtures
    elif fixtures:
        for item in fixtures:
            if isinstance(item, dict):
                fixture_list.append(dict(item))
            else:
                fixture_list.append(
                    {
                        "path": getattr(item, "path", ""),
                        "content": getattr(item, "content", ""),
                    }
                )
    if not isinstance(cases, list):
        return cases, fixture_list
    fixed_cases: list = []
    for case in cases:
        if not isinstance(case, dict):
            fixed_cases.append(case)
            continue
        steps = case.get("steps")
        if not isinstance(steps, list) or not steps:
            fixed_cases.append(case)
            continue
        case_id = case.get("case_id") if isinstance(case.get("case_id"), str) else None
        case_title = case.get("title") if isinstance(case.get("title"), str) else None
        steps = heal_strip_bogus_chat_history_out_flags(steps)
        steps = heal_orphan_scratch_artifact_reads(
            steps,
            fixtures=fixture_list,
            case_id=case_id,
            title=case_title,
        )
        steps = _drop_conflicting_json_on_text_probes(steps)
        steps = _relocate_json_oracles_off_scratch_writes(steps)
        # Deduplicate illegal double --out bindings before proof analysis.
        cleaned_steps: list = []
        for step in steps:
            if not isinstance(step, dict):
                cleaned_steps.append(step)
                continue
            step_data = dict(step)
            argv = step_data.get("argv") if isinstance(step_data.get("argv"), list) else None
            deduped = _dedupe_scratch_out_flags(argv)
            if deduped is not None:
                step_data["argv"] = deduped
            cleaned_steps.append(step_data)
        steps = cleaned_steps
        proof_needed: list[tuple[int, str, int]] = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            argv = step.get("argv") if isinstance(step.get("argv"), list) else []
            assertions = step.get("assertions") if isinstance(step.get("assertions"), list) else []
            py_src = _python_c_source(argv)
            if (
                py_src
                and not _python_c_emits_json_stdout(py_src)
                and _step_has_text_oracle(assertions)
            ):
                # Text probe already proves the business outcome.
                continue
            written = sorted(_scratch_paths_written(argv))
            json_written = [
                path for path in written if path.casefold().endswith(".json")
            ]
            has_json = any(
                isinstance(item, dict)
                and isinstance(item.get("kind"), str)
                and item["kind"].startswith("json_")
                for item in assertions
            )
            if json_written and not has_json:
                target = json_written[0]
                later_proves = False
                for later in steps[index + 1 :]:
                    if not isinstance(later, dict):
                        continue
                    later_argv = " ".join(
                        str(item)
                        for item in (
                            later.get("argv") if isinstance(later.get("argv"), list) else []
                        )
                    )
                    if target not in later_argv:
                        continue
                    later_assertions = (
                        later.get("assertions")
                        if isinstance(later.get("assertions"), list)
                        else []
                    )
                    if any(
                        isinstance(item, dict)
                        and isinstance(item.get("kind"), str)
                        and item["kind"].startswith("json_")
                        for item in later_assertions
                    ):
                        later_proves = True
                        break
                if later_proves:
                    continue
                timeout = int(step.get("timeout_seconds") or 60)
                proof_needed.append((index, target, timeout))
        case_data = dict(case)
        case_data["steps"] = steps
        if not proof_needed:
            fixed_cases.append(case_data)
            continue

        proof_map = {index: (target, timeout) for index, target, timeout in proof_needed}
        new_steps: list = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                new_steps.append(step)
                continue
            step_data = dict(step)
            new_steps.append(step_data)
            if index not in proof_map:
                continue
            target, timeout = proof_map[index]
            readback = _scratch_json_readback_step(target, timeout_seconds=timeout)
            if len(new_steps) + 1 <= 4:
                new_steps.append(readback)
                continue
            # Free budget by dropping dispensable companions (not the writer).
            freed = False
            for drop_index in range(len(new_steps) - 2, -1, -1):
                if not _step_is_dispensable_for_json_proof(new_steps[drop_index]):
                    continue
                new_steps.pop(drop_index)
                freed = True
                break
            if freed and len(new_steps) + 1 <= 4:
                new_steps.append(readback)
                continue
            # Last resort: attach json_exists on the writer (CLI must also print).
            assertions = (
                list(step_data["assertions"])
                if isinstance(step_data.get("assertions"), list)
                else []
            )
            already_json = any(
                isinstance(item, dict)
                and isinstance(item.get("kind"), str)
                and item["kind"].startswith("json_")
                for item in assertions
            )
            if not already_json:
                assertions.append(
                    {
                        "kind": "json_exists",
                        "pointer": "",
                        "basis": (
                            f"Command must also print the JSON written to {target} "
                            "on stdout (harness json_* reads stdout only) "
                            "[normalized scratch json proof]."
                        ),
                    }
                )
                step_data["assertions"] = assertions
        case_data["steps"] = new_steps[:4]
        # Proof insertion is write-then-read; re-heal covers leftover orphan reads.
        case_data["steps"] = heal_orphan_scratch_artifact_reads(
            case_data.get("steps") if isinstance(case_data.get("steps"), list) else [],
            fixtures=fixture_list,
            case_id=case_id,
            title=case_title,
        )
        fixed_cases.append(case_data)
    return fixed_cases, fixture_list


def _requested_sample_count(*texts: str | None) -> int | None:
    """Parse a minimum sample-fixture count from requirement text (e.g. 10-20).

    Accepts ASCII and common Unicode dashes (U+2013 en-dash, U+2014 em-dash).
    """
    blob = " ".join(text for text in texts if isinstance(text, str))
    if not blob.strip():
        return None
    # Normalize fancy dashes so LLM/copy-paste ranges still parse.
    blob = (
        blob.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("～", "-")
        .replace("~", "-")
    )
    # Allow short modifiers between the count and the sample noun
    # (e.g. "10–20 条真实风格的示例工单数据").
    sample_noun = (
        r"(?:示例|样例|样本|tickets?|samples?|examples?|records?|工单|票据)"
    )
    patterns = (
        rf"(?i)(\d{{1,2}})\s*[-到至]\s*(\d{{1,2}})\s*(?:条|个|份)?(?:[^0-9\n]{{0,16}}?){sample_noun}",
        rf"(?i)(?:至少|不少于|提供)\s*(\d{{1,2}})\s*(?:[-到至]\s*\d{{1,2}}\s*)?(?:条|个|份)?(?:[^0-9\n]{{0,16}}?){sample_noun}",
        r"(?i)(\d{1,2})\s*(?:to|-)\s*(\d{1,2})\s+(?:sample|example|ticket)s?",
        r"(?i)(?:at\s+least|provide)\s+(\d{1,2})\s+(?:sample|example|ticket)s?",
    )
    for pattern in patterns:
        match = re.search(pattern, blob)
        if not match:
            continue
        nums = [int(group) for group in match.groups() if group]
        if not nums:
            continue
        return max(1, min(20, min(nums)))
    return None


def largest_json_sample_fixture_count(fixtures: list | tuple | None) -> int:
    """Largest JSON-array fixture length (0 when none)."""
    best = 0
    if not fixtures:
        return best
    for fixture in fixtures:
        content = (
            fixture.get("content")
            if isinstance(fixture, dict)
            else getattr(fixture, "content", None)
        )
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(payload, list):
            best = max(best, len(payload))
    return best


def ensure_sample_fixture_volume(
    fixtures: list,
    *,
    request: str | None = None,
    criteria: list | tuple | None = None,
) -> list:
    """Grow under-sized JSON sample arrays when the request asks for N examples.

    Domain-agnostic: clone existing objects and uniquify common id fields. Never
    invents schema keys that are not already present in the seed rows.
    """
    if not isinstance(fixtures, list) or not fixtures:
        return fixtures
    criteria_text = " ".join(str(item) for item in (criteria or ()) if item)
    minimum = _requested_sample_count(request, criteria_text)
    if minimum is None:
        return fixtures

    fixed: list = []
    expanded_once = False
    for fixture in fixtures:
        if not isinstance(fixture, dict) or expanded_once:
            fixed.append(fixture)
            continue
        path = str(fixture.get("path") or "")
        content = fixture.get("content")
        path_cf = path.casefold()
        if not (
            path_cf.endswith(".json")
            and any(
                token in path_cf
                for token in (
                    "ticket",
                    "sample",
                    "example",
                    "data",
                    "fixture",
                    "record",
                    "inbox",
                    "cases",
                )
            )
        ):
            fixed.append(fixture)
            continue
        if not isinstance(content, str):
            fixed.append(fixture)
            continue
        try:
            payload = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            fixed.append(fixture)
            continue
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
            fixed.append(fixture)
            continue
        if len(payload) >= minimum:
            fixed.append(fixture)
            continue
        seed = payload
        grown = list(seed)
        index = len(grown)
        while len(grown) < minimum:
            template = dict(seed[index % len(seed)])
            index += 1
            suffix = f"{index:03d}"
            for key, value in list(template.items()):
                key_cf = str(key).casefold()
                if not isinstance(value, str):
                    continue
                if key_cf.endswith("_id") or key_cf in {"id", "ticket", "ticketid"}:
                    # Keep prefix letters, rewrite trailing digits.
                    prefix = re.sub(r"\d+$", "", value) or value[:1] or "S"
                    template[key] = f"{prefix}{suffix}"
            grown.append(template)
        item = dict(fixture)
        item["content"] = json.dumps(grown, ensure_ascii=False, indent=2) + "\n"
        if "basis" in item and isinstance(item["basis"], str):
            item["basis"] = f"{item['basis'].rstrip()} [normalized sample volume]"
        fixed.append(item)
        expanded_once = True
    return fixed


# Meta vocabulary often used as stdout_contains oracles for JSON CLIs. These
# words describe the process, not substrings that appear in structured stdout.
_JSON_STDOUT_META_WORDS = frozenset({
    "tickets",
    "ticket",
    "triaged",
    "ingested",
    "processed",
    "records",
    "items",
    "results",
    "result",
    "output",
    "data",
    "list",
    "array",
    "loaded",
    "parsed",
    "valid",
    "completed",
    "done",
    "ok",
    "success",
    "successful",
})


def _fixture_paths(fixtures: list | tuple | None) -> set[str]:
    paths: set[str] = set()
    if not fixtures:
        return paths
    for fixture in fixtures:
        raw = fixture.get("path") if isinstance(fixture, dict) else getattr(fixture, "path", None)
        if not isinstance(raw, str) or not raw.strip():
            continue
        norm = raw.replace("\\", "/").lstrip("./").strip()
        if norm and not norm.startswith("{"):
            paths.add(norm)
    return paths


def _fixture_content_by_path(fixtures: list | tuple | None) -> dict[str, str]:
    """Map fixture relative path (casefold) → content string."""
    mapping: dict[str, str] = {}
    if not fixtures:
        return mapping
    for fixture in fixtures:
        if isinstance(fixture, dict):
            raw = fixture.get("path")
            content = fixture.get("content")
        else:
            raw = getattr(fixture, "path", None)
            content = getattr(fixture, "content", None)
        if not isinstance(raw, str) or not raw.strip():
            continue
        if not isinstance(content, str):
            continue
        norm = raw.replace("\\", "/").lstrip("./").strip()
        if norm and not norm.startswith("{"):
            mapping[norm.casefold()] = content
    return mapping


def rewrite_argv_fixture_paths(
    argv: list | tuple | None,
    fixtures: list | tuple | None,
) -> list[str] | None:
    """Rewrite workspace-relative argv paths that match fixture paths to {fixtures}/….

    Acceptance fixtures are mounted read-only at /fixtures. Commands that cite
    ``data/foo.json`` without the placeholder fail when the file exists only in
    the fixture pack, not in the generated workspace.
    """
    if not isinstance(argv, (list, tuple)) or not argv:
        return None
    paths = _fixture_paths(fixtures)
    if not paths:
        return None
    rewritten: list[str] = []
    changed = False
    for item in argv:
        token = str(item)
        if (
            token.startswith("{fixtures}")
            or token.startswith("{scratch}")
            or token.startswith("-")
            or "=" in token[:32]
        ):
            rewritten.append(token)
            continue
        norm = token.replace("\\", "/").lstrip("./")
        if norm in paths:
            rewritten.append(f"{{fixtures}}/{norm}")
            changed = True
            continue
        rewritten.append(token)
    return rewritten if changed else None


def _json_data_cli_argv(argv: list | tuple | None) -> bool:
    """True when argv looks like a structured-data CLI (not help/docs/pytest)."""
    args = [str(item) for item in (argv or ())]
    if not args:
        return False
    text = " ".join(args).casefold()
    if "--help" in text or "-h" in args or "pytest" in text:
        return False
    if _python_c_source(args):
        return False
    verbs = (
        "ingest",
        "triage",
        "batch",
        "draft",
        "export",
        "query",
        "load",
        "parse",
        "classify",
        "summarize",
        "report",
    )
    return any(
        re.search(rf"(?:^|[\s/\\]){re.escape(verb)}(?:\s|$)", text)
        for verb in verbs
    )


def _docs_verify_script_path(
    fixtures: list | tuple | None,
    *,
    case_id: str | None = None,
    title: str | None = None,
) -> str | None:
    """Pick a fixture script intended to verify docs/README when present."""
    paths = sorted(_fixture_paths(fixtures))
    if not paths:
        return None
    blob = f"{case_id or ''} {title or ''}".casefold()
    ranked: list[tuple[int, str]] = []
    for path in paths:
        leaf = path.rsplit("/", 1)[-1].casefold()
        if not leaf.endswith(".py"):
            continue
        if not any(
            token in leaf
            for token in ("verify", "check", "validate", "assert", "readme", "docs")
        ):
            continue
        score = 0
        if "readme" in leaf or "docs" in leaf:
            score += 2
        if "readme" in blob or "docs" in blob:
            score += 1
        ranked.append((score, path))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked[0][1]


def _is_engineering_whitebox_criterion(text: str | None) -> bool:
    """True when a project criterion is an engineering-suite / SDK white-box check.

    Such criteria must not drive black-box acceptance cases (empty argv, mock urllib,
    assert chat/completions URLs, etc.).
    """
    blob = (text or "").casefold()
    if not blob.strip():
        return False
    needles = (
        "urllib",
        "urlopen",
        "chat/completions",
        "chat completion",
        "compatible-mode",
        "mocking urllib",
        "mock urllib",
        "/api/embeddings",
        "requests.post",
        "openai sdk",
        "asserting request url",
        "assert request url",
        "llmclient.chat sends a post",
        "llmclient.embed sends a post",
        "test_llm_client",
        "observable via the llm client",
        "llm client's http",
        "llm client http",
        "http request was actually made",
        "makes at least one chat completion call",
    )
    if any(token in blob for token in needles):
        return True
    if "llm client" in blob and any(
        token in blob for token in ("http", "post", "url", "endpoint", "mock")
    ):
        return True
    # "observable HTTP call to Ollama during ask" style white-box proofs.
    if any(token in blob for token in ("ollama", "endpoint", "http")) and any(
        token in blob
        for token in (
            "observable",
            "http request",
            "chat completion",
            "llm client",
            "可观测",
            "观察到",
        )
    ):
        return True
    return False


def _is_http_client_whitebox_case(
    *,
    case_id: str | None = None,
    title: str | None = None,
) -> bool:
    """True when a case tries to white-box assert HTTP/SDK client wiring.

    Those belong in the engineering suite, not black-box acceptance.
    """
    blob = f"{case_id or ''} {title or ''}".casefold()
    needles = (
        "urllib",
        "urlopen",
        "chat/completions",
        "compatible-mode",
        "verify_llm_client_http",
        "verify_llm_client",
        "llm_client_http",
        "llm_client_usage",
        "http client",
        "mock urllib",
        "requests.post",
        "openai sdk",
        "/api/embeddings",
        "embeddings by mocking",
    )
    if any(token in blob for token in needles):
        return True
    if "llm_client" in blob and any(
        token in blob for token in ("http", "url", "post", "endpoint", "wire", "usage")
    ):
        return True
    return False


def _is_static_import_probe_case(
    *,
    case_id: str | None = None,
    title: str | None = None,
    argv: list | tuple | None = None,
) -> bool:
    """True when a case white-boxes sys.modules / heavy-ML import absence.

    ed887: no_heavy_ml_imports via python -c assert torch not in sys.modules.
    Static dependency bans belong in planning/codegen/tests, not acceptance.
    """
    blob = f"{case_id or ''} {title or ''}".casefold().replace("-", "_")
    id_markers = (
        "no_heavy",
        "heavy_ml",
        "no_torch",
        "without_ml",
        "ml_imports",
        "no_ml_import",
        "without_heavy",
        "ban_torch",
        "forbid_torch",
    )
    if any(marker in blob for marker in id_markers):
        return True
    if ("torch" in blob or "tensorflow" in blob or "sentence" in blob) and any(
        token in blob
        for token in ("import", "sys.modules", "dependency", "libraries", "重型")
    ):
        return True
    src = _python_c_source(argv)
    if isinstance(src, str) and src.strip():
        src_cf = src.casefold()
        probes_modules = "sys.modules" in src_cf or "importlib" in src_cf
        names_heavy = any(
            token in src_cf
            for token in (
                "torch",
                "tensorflow",
                "sentence_transformers",
                "sentence-transformers",
                "transformers",
            )
        )
        if probes_modules and names_heavy:
            return True
    return False


def _token_in_blob(blob: str, token: str) -> bool:
    """Substring match with word boundaries for very short tokens (im/ok)."""
    if not blob or not token:
        return False
    if len(token) <= 2:
        return bool(
            re.search(
                rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])",
                blob,
                flags=re.IGNORECASE,
            )
        )
    return token.casefold() in blob.casefold()


# Minimal PDF-1.4 with extractable Latin text (pypdf / simple parsers).
_MINIMAL_TEXT_PDF = (
    "%PDF-1.4\n"
    "1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj\n"
    "2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj\n"
    "3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
    "/Contents 4 0 R /Resources<< /Font<< /F1 5 0 R >> >> >>endobj\n"
    "4 0 obj<< /Length 68 >>stream\n"
    "BT /F1 12 Tf 72 720 Td (Artificial intelligence sample document.) Tj ET\n"
    "endstream\nendobj\n"
    "5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj\n"
    "xref\n0 6\n0000000000 65535 f \n"
    "0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n"
    "0000000266 00000 n \n0000000385 00000 n \n"
    "trailer<< /Size 6 /Root 1 0 R >>\nstartxref\n456\n%%EOF\n"
)


def _pdf_has_extractable_text(content: str | None) -> bool:
    """Heuristic: PDF body contains a text-showing operator with letters."""
    if not isinstance(content, str) or not content.lstrip().startswith("%PDF"):
        return False
    if re.search(r"\([A-Za-z][^()]{2,}\)\s*Tj", content):
        return True
    if re.search(r"\[\s*\([A-Za-z]", content) and "TJ" in content:
        return True
    return False


def _draft_needs_pdf_fixture(
    *,
    criteria: list | tuple | None = None,
    cases: list | tuple | None = None,
    request: str | None = None,
) -> bool:
    blob_parts = [request or ""]
    if isinstance(criteria, (list, tuple)):
        blob_parts.extend(str(item) for item in criteria if item)
    if isinstance(cases, (list, tuple)):
        for case in cases:
            if isinstance(case, dict):
                blob_parts.append(str(case.get("case_id") or ""))
                blob_parts.append(str(case.get("title") or ""))
                for step in case.get("steps") or []:
                    if isinstance(step, dict) and isinstance(step.get("argv"), list):
                        blob_parts.extend(str(item) for item in step["argv"])
            else:
                blob_parts.append(str(getattr(case, "case_id", "") or ""))
                blob_parts.append(str(getattr(case, "title", "") or ""))
    blob = " ".join(blob_parts).casefold()
    return ".pdf" in blob or bool(
        re.search(r"\bpdf\b", blob)
    ) or "path_to_pdf" in blob or "pdf_file" in blob


def ensure_pdf_text_fixtures(
    fixtures: list,
    *,
    request: str | None = None,
    criteria: list | tuple | None = None,
    cases: list | tuple | None = None,
) -> list:
    """Replace empty PDF skeletons with a minimal extractable-text PDF.

    ed887: structural-only sample.pdf yields zero chunks and fails load proofs.
    """
    working = list(fixtures) if isinstance(fixtures, list) else []
    needs = _draft_needs_pdf_fixture(criteria=criteria, cases=cases, request=request)
    if not needs and not any(
        isinstance(item, dict)
        and str(item.get("path") or "").casefold().endswith(".pdf")
        for item in working
    ):
        return working
    fixed: list = []
    saw_pdf = False
    for item in working:
        if not isinstance(item, dict):
            fixed.append(item)
            continue
        path = str(item.get("path") or "")
        if not path.casefold().endswith(".pdf"):
            fixed.append(item)
            continue
        saw_pdf = True
        content = item.get("content") if isinstance(item.get("content"), str) else ""
        if _pdf_has_extractable_text(content):
            fixed.append(item)
            continue
        healed = dict(item)
        healed["content"] = _MINIMAL_TEXT_PDF
        healed.pop("basis", None)
        fixed.append(healed)
    if needs and not saw_pdf:
        fixed.append(
            {
                "path": "sample.pdf",
                "content": _MINIMAL_TEXT_PDF,
            }
        )
    return fixed


def heal_empty_step_argv(
    argv: list | tuple | None,
    *,
    case_id: str | None = None,
    case_kind: str | None = None,
    title: str | None = None,
    fixtures: list | tuple | None = None,
) -> list[str] | None:
    """Fill empty argv when a docs verify script or README probe is available."""
    if isinstance(argv, (list, tuple)) and any(str(item).strip() for item in argv):
        return None
    script = _docs_verify_script_path(fixtures, case_id=case_id, title=title)
    if script:
        fixture_path = f"{{fixtures}}/{script}"
        return [
            "python",
            "-c",
            (
                "import runpy; "
                f"runpy.run_path({fixture_path!r}, run_name='__main__')"
            ),
        ]
    if _docs_case_blob(case_id=case_id or "", case_kind=case_kind, title=title):
        return [
            "python",
            "-c",
            "print(open('README.md', encoding='utf-8').read())",
        ]
    return None


def rewrite_uniform_json_document_wrappers(
    assertions: list,
    *,
    argv: list | tuple | None = None,
    title: str | None = None,
    case_id: str | None = None,
) -> list | None:
    """Strip a shared /<doc>/… JSON pointer prefix when stdout is that document.

    Example: batch summary oracles using /summary/total while the CLI prints the
    summary object at the root → /total. Only rewrites when every json_* pointer
    in the step shares the same first segment and that segment is evidenced in
    basis/title as a document field qualifier (summary.total).
    """
    if not isinstance(assertions, list) or not assertions:
        return None
    json_items: list[tuple[int, dict, str]] = []
    for index, assertion in enumerate(assertions):
        if not isinstance(assertion, dict):
            continue
        kind = assertion.get("kind")
        if kind not in {"json_exists", "json_equals", "json_number_close"}:
            continue
        pointer = assertion.get("pointer")
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            return None
        parts = [part for part in pointer.split("/") if part != ""]
        if len(parts) < 2:
            return None
        if parts[0].isdigit():
            return None
        json_items.append((index, assertion, parts[0]))
    if not json_items:
        return None
    wrappers = {wrapper for _index, _item, wrapper in json_items}
    if len(wrappers) != 1:
        return None
    wrapper = next(iter(wrappers))
    basis_blob = " ".join(
        str(item.get("basis") or "")
        for _index, item, _wrapper in json_items
    )
    evidence = f"{basis_blob} {title or ''} {case_id or ''} {' '.join(str(a) for a in (argv or ()))}"
    evidenced = bool(
        re.search(rf"\b{re.escape(wrapper)}\.\w+", evidence, flags=re.IGNORECASE)
        or re.search(
            rf"/{re.escape(wrapper)}/",
            evidence,
            flags=re.IGNORECASE,
        )
        or re.search(
            rf"\b{re.escape(wrapper)}\b(?:\s+(?:object|document|structure|fields?|payload))",
            evidence,
            flags=re.IGNORECASE,
        )
    )
    if not evidenced:
        return None
    prefix = f"/{wrapper}/"
    changed = False
    rewritten = [dict(item) if isinstance(item, dict) else item for item in assertions]
    for index, _item, _wrapper in json_items:
        current = rewritten[index]
        pointer = current.get("pointer")
        if not isinstance(pointer, str) or not pointer.startswith(prefix):
            continue
        rest = pointer[len(prefix) :]
        if not rest:
            continue
        current["pointer"] = f"/{rest}"
        basis = current.get("basis")
        if isinstance(basis, str) and basis.strip():
            current["basis"] = f"{basis.rstrip()} [normalized json document wrapper]"
        else:
            current["basis"] = (
                f"Normalized /{wrapper}/… pointer onto the document root."
            )
        rewritten[index] = current
        changed = True
    return rewritten if changed else None


# Canonical text-CLI load/ingest success oracle (KB-QA prints lines, not JSON).
LOAD_SUCCESS_STDOUT_ORACLE = "index_status: success"


def as_text_cli_load_success_assertion(
    assertion: dict | None = None,
    *,
    note: str = (
        "Load/ingest CLI prints text success markers; use stdout_contains "
        "[normalized]."
    ),
) -> dict:
    """Pin a load/ingest success proof to text stdout (never json_equals pointer)."""
    prior = dict(assertion) if isinstance(assertion, dict) else {}
    basis = prior.get("basis") if isinstance(prior.get("basis"), str) else None
    item = {
        "kind": "stdout_contains",
        "expected": LOAD_SUCCESS_STDOUT_ORACLE,
    }
    if isinstance(basis, str) and basis.strip():
        if note and note not in basis:
            item["basis"] = f"{basis.rstrip()} {note}"
        else:
            item["basis"] = basis
    else:
        item["basis"] = note
    return item


def rewrite_json_cli_meta_contains(
    assertion: dict,
    *,
    argv: list | tuple | None = None,
    title: str | None = None,
    case_id: str | None = None,
    case_kind: str | None = None,
    text_cli: bool = False,
) -> dict | None:
    """Rewrite process-meta stdout_contains on JSON CLIs to id / json_exists proofs."""
    if not isinstance(assertion, dict):
        return None
    if assertion.get("kind") != "stdout_contains":
        return None
    expected = assertion.get("expected")
    if not isinstance(expected, str):
        return None
    basis = assertion.get("basis") if isinstance(assertion.get("basis"), str) else None
    status_focus = any(
        token in f"{basis or ''} {title or ''} {case_id or ''}".casefold()
        for token in ("index_status", "ingestion_status", "success")
    )
    load_focus = any(
        token
        in f"{case_id or ''} {title or ''} {' '.join(str(x) for x in (argv or ()))}".casefold()
        for token in ("load", "ingest", "index")
    )
    # Load/ingest success: pin text stdout oracle — never json_equals /index_status
    # (888a5a8). Runs before the JSON-CLI gate so text load CLIs are not misclassified.
    if (
        load_focus
        and status_focus
        and expected.strip().casefold() in _JSON_STDOUT_META_WORDS
    ):
        return as_text_cli_load_success_assertion(
            assertion,
            note="[normalized load success→stdout_contains index_status: success]",
        )
    # Text CLIs (local KB-QA): never rewrite remaining meta words into JSON proofs.
    if text_cli:
        return None
    if not _json_data_cli_argv(argv):
        return None
    if _docs_case_blob(case_id=case_id or "", case_kind=case_kind, title=title):
        return None
    if expected.strip().casefold() not in _JSON_STDOUT_META_WORDS:
        return None
    entity = _entity_token_from_basis(basis, title)
    item = dict(assertion)
    if entity and entity.strip().casefold() not in _JSON_STDOUT_META_WORDS:
        item["expected"] = entity
        if basis and basis.strip():
            item["basis"] = f"{basis.rstrip()} [normalized json-cli meta contains]"
        else:
            item["basis"] = f"Normalized meta contains oracle to entity {entity!r}."
        return item
    # No evidenced entity token: require a structural JSON proof instead.
    item["kind"] = "json_exists"
    item["expected"] = None
    item["pointer"] = "/0"
    if basis and basis.strip():
        item["basis"] = f"{basis.rstrip()} [normalized json-cli meta contains→json_exists]"
    else:
        item["basis"] = (
            "Normalized meta contains oracle to json_exists /0 for JSON array stdout."
        )
    return item


class AcceptanceAssertion(_Record):
    model_config = ConfigDict(
        json_schema_extra=_acceptance_assertion_json_schema
    )
    # Release-gate assertions must be objectively executable. Advisory
    # "semantic" rubrics are rejected by schema so they cannot enter drafts.
    kind: Literal[
        "exit_code",
        "stdout_contains",
        "stdout_not_contains",
        "stderr_contains",
        "stderr_not_contains",
        "json_equals",
        "json_number_close",
        "json_exists",
    ]
    basis: Text  # proposed oracle / rationale; not proof of correctness
    expected: Annotated[str, StringConstraints(max_length=8000)] | None = None
    pointer: Annotated[str, StringConstraints(max_length=512)] | None = None
    tolerance: Annotated[float, Field(ge=0, le=1_000_000)] | None = None

    @model_validator(mode="after")
    def check_contract(self) -> Self:
        json_kind = self.kind.startswith("json_")
        if json_kind:
            if self.pointer is None or (self.pointer and not self.pointer.startswith("/")):
                raise ValueError("JSON assertions require an RFC 6901 pointer (empty for root).")
            if re.search(r"~(?![01])", self.pointer):
                raise ValueError("Invalid JSON pointer escape.")
        elif self.pointer is not None:
            raise ValueError("Pointer is only valid for JSON assertions.")
        if self.kind == "json_number_close":
            if self.tolerance is None:
                raise ValueError("Numeric assertion requires absolute tolerance.")
        elif self.tolerance is not None:
            raise ValueError("Tolerance is only valid for numeric assertions.")
        if self.kind == "json_exists":
            if self.expected is not None:
                raise ValueError("json_exists does not accept expected.")
            return self
        if self.expected is None or not self.expected.strip():
            raise ValueError(
                "Assertion requires nonblank expected value. "
                f"kind={self.kind}; "
                f"expected_type={type(self.expected).__name__}; "
                f"expected={self.expected!r}"
            )
        if self.kind in {"exit_code", "json_equals", "json_number_close"}:
            value = _strict_json(self.expected)
            if self.kind == "exit_code":
                # Single code or a small allow-list (e.g. no-args usage: 1 or 2).
                codes: list[int]
                if type(value) is int:
                    codes = [value]
                elif (
                    isinstance(value, list)
                    and value
                    and all(type(item) is int for item in value)
                ):
                    codes = list(value)
                else:
                    raise ValueError(
                        "Exit code must be a JSON integer in 0..255, "
                        "or a non-empty JSON array of such integers."
                    )
                if any(not 0 <= code <= 255 for code in codes):
                    raise ValueError("Exit code must be a JSON integer in 0..255.")
                if len(codes) > 8:
                    raise ValueError("Exit code allow-list may contain at most 8 values.")
            if self.kind == "json_number_close":
                if type(value) not in {int, float}:
                    raise ValueError("Numeric assertion requires a JSON number.")
                try:
                    is_finite = math.isfinite(value)
                except OverflowError:
                    is_finite = False
                if not is_finite:
                    raise ValueError("Expected numeric value is too large.")
        return self


class AcceptanceFixture(_Record):
    path: str
    content: Annotated[str, StringConstraints(max_length=16384)]

    @model_validator(mode="after")
    def check_path(self) -> Self:
        if validate_project_path(self.path) != self.path:
            raise ValueError("Fixture path must be canonical.")
        if "\x00" in self.content:
            raise ValueError("Fixture cannot contain NUL.")
        return self


class AcceptanceStep(_Record):
    argv: tuple[Argument, ...] = Field(max_length=32)
    stdin: Annotated[str, StringConstraints(max_length=16000)] = ""
    timeout_seconds: int = Field(ge=1, le=300, default=60)
    assertions: tuple[AcceptanceAssertion, ...] = Field(min_length=2, max_length=16)

    @model_validator(mode="after")
    def check_step(self) -> Self:
        if any("\x00" in x for x in (*self.argv, self.stdin)):
            raise ValueError("NUL in invocation input.")
        if sum(a.kind == "exit_code" for a in self.assertions) != 1:
            raise ValueError("Each step needs exactly one exit_code assertion.")
        return self


class AcceptanceCase(_Record):
    case_id: Identifier
    title: Text
    kind: Literal["startup", "behavior", "negative", "persistence"]
    criterion_indices: tuple[Annotated[int, Field(ge=1, le=30)], ...] = Field(max_length=30)
    requires_model: bool
    steps: tuple[AcceptanceStep, ...] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def check_case(self) -> Self:
        _unique(self.criterion_indices, "criterion index")
        if self.kind != "startup" and not self.criterion_indices:
            raise ValueError("Business cases must cover at least one criterion.")
        if self.kind == "startup" and self.requires_model:
            raise ValueError("Startup check must not require a real model.")
        return self


class AcceptanceDraft(_Record):
    """LLM-produced data; always unapproved until independently verified."""
    launch: Literal["script", "module"]
    fixtures: tuple[AcceptanceFixture, ...] = Field(max_length=12, default=())
    cases: tuple[AcceptanceCase, ...] = Field(min_length=2, max_length=24)

    @model_validator(mode="after")
    def check_draft(self) -> Self:
        _unique([c.case_id for c in self.cases], "case ID")
        paths = [f.path.casefold() for f in self.fixtures]
        _unique(paths, "fixture path")
        for path in paths:
            if any(other.startswith(path + "/") for other in paths):
                raise ValueError("Fixture file/directory conflict.")
        if sum(len(f.content.encode("utf-8")) for f in self.fixtures) > 65536:
            raise ValueError("Fixture data exceeds 64 KiB.")
        if not any(c.kind == "startup" for c in self.cases):
            raise ValueError("Missing startup case.")
        if not any(c.kind == "behavior" for c in self.cases):
            raise ValueError("Missing positive behavior case.")
        if sum(s.timeout_seconds for c in self.cases for s in c.steps) > 1800:
            raise ValueError("Total declared timeouts exceed 1800 seconds.")
        return self


class AcceptancePlan(_Record):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["draft"] = "draft"
    project_name: str
    entrypoint: str
    request_digest: Digest
    project_plan_digest: Digest
    criteria: tuple[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)], ...] = Field(min_length=1, max_length=30)
    draft: AcceptanceDraft

    @model_validator(mode="after")
    def check_coverage(self) -> Self:
        if validate_project_path(self.entrypoint) != self.entrypoint or not self.entrypoint.endswith(".py"):
            raise ValueError("Invalid Python entrypoint.")
        required = set(range(1, len(self.criteria) + 1))
        covered = set()
        for case in self.draft.cases:
            indices = set(case.criterion_indices)
            if not indices <= required:
                raise ValueError("Unknown criterion index.")
            if case.kind != "startup":
                covered.update(indices)
        uncovered = required - covered
        # Suite-only / static-architecture criteria are enforced outside black-box
        # acceptance (testing_and_repair, planning guards) — allow them uncovered.
        uncovered = {
            index
            for index in uncovered
            if not _criterion_skipped_in_acceptance_coverage(self.criteria[index - 1])
        }
        if uncovered:
            raise ValueError(f"Uncovered criteria: {sorted(uncovered)}")
        return self
