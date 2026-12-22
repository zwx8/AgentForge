from __future__ import annotations

import ast
from typing import Any

from backend.app.agents.generator.code_generation_context import (
    CodeGenerationContext,
)

CODE_GENERATION_CONTRACT = """
MANDATORY ENGINEERING CONTRACT

1. PUBLIC INTERFACE PRESERVATION

Every planned public interface must be implemented
at the exact scope required by its signature.

A module-level function must remain a module-level
function.

A method inside a class is not a substitute for a
required module-level function.

You may introduce private helper functions and
internal classes, but the planned public interfaces
must remain available to dependent files.

Preserve required parameter names, parameter kinds,
default-value presence, and synchronous or
asynchronous function kind.

Do not silently redesign the public API.

2. FUNCTIONAL PRESERVATION

Implement the actual behavior requested by the user.

Never replace required functionality with dummy data,
simulated behavior, arbitrary constants, fabricated
results, or demonstration-only implementations.

Do not remove required functionality merely to
eliminate a validation error.

A syntactically valid file that does not implement
the requested behavior is not an acceptable result.

Mocks and test doubles may be used in test files
where appropriate, but not as replacements for
required production behavior.

3. DEPENDENCY CONSISTENCY

Use Python standard-library modules, declared
third-party dependencies, and declared local
file dependencies.

Do not assume a package is part of the Python
standard library simply because another package
depends on it.

Do not remove an import while continuing to use
names provided by that import.

Do not replace real functionality with a fake
implementation to avoid an undeclared dependency.

If the current project plan cannot support a correct
implementation, do not conceal the conflict by
fabricating a successful implementation.

4. REPAIR CONSISTENCY

When repairing a file, address all validation
feedback while preserving the original user
requirements and all previously correct behavior.

Do not reintroduce previously corrected errors.

Before returning the file, check that every planned
public interface exists at the required scope.

Check that imported modules, referenced names,
function calls, and dependency interfaces remain
consistent.

Return the complete target file using the existing
JSON output contract.
""".strip()


def _parse_signature(
    signature: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | None:
    signature = signature.strip()

    if not signature:
        return None

    normalized = signature

    if normalized.startswith("async ") and not normalized.startswith("async def "):
        normalized = "async def " + normalized[len("async ") :]

    elif not normalized.startswith(("def ", "async def ", "class ")):
        normalized = "def " + normalized

    header = normalized.rstrip()

    if not header.endswith(":"):
        header += ":"

    candidates = (
        signature,
        normalized,
        header + "\n    pass",
    )

    for candidate in dict.fromkeys(candidates):
        try:
            tree = ast.parse(candidate)

        except (
            SyntaxError,
            ValueError,
            RecursionError,
        ):
            continue

        if len(tree.body) != 1:
            continue

        node = tree.body[0]

        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            return node

    return None


def build_interface_contract(
    context: CodeGenerationContext,
) -> list[dict[str, Any]]:
    """Convert planned interfaces into explicit scope contracts."""

    if not isinstance(
        context,
        CodeGenerationContext,
    ):
        raise TypeError("context must be a CodeGenerationContext.")

    contracts = []

    for interface in context.target_file.interfaces:
        parsed = _parse_signature(interface.signature)

        contract = {
            "name": interface.name,
            "signature": interface.signature,
            "description": interface.description,
            "scope": "unspecified",
            "kind": "unspecified",
        }

        if isinstance(parsed, ast.AsyncFunctionDef):
            contract["scope"] = "module"
            contract["kind"] = "async_function"

        elif isinstance(parsed, ast.FunctionDef):
            contract["scope"] = "module"
            contract["kind"] = "function"

        elif isinstance(parsed, ast.ClassDef):
            contract["scope"] = "module"
            contract["kind"] = "class"

        contracts.append(contract)

    return contracts


def build_generation_contract(
    context: CodeGenerationContext,
) -> dict[str, Any]:
    """Build explicit, application-independent constraints."""

    if not isinstance(
        context,
        CodeGenerationContext,
    ):
        raise TypeError("context must be a CodeGenerationContext.")

    return {
        "target_path": context.target_path,
        "file_kind": context.target_file.kind.value,
        "required_public_interfaces": (build_interface_contract(context)),
        "declared_external_dependencies": [
            dependency.model_dump(mode="json") for dependency in context.project_plan.dependencies
        ],
        "declared_local_dependencies": list(context.target_file.depends_on),
        "preserve_user_functionality": True,
        "allow_fake_production_implementation": False,
        "allow_silent_interface_changes": False,
    }
