"""Static import boundary checks for the isolated M4 package.

This checker parses source without importing the source modules. Dynamic imports
are rejected unless they can be statically recognized as an allowed literal.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


FORBIDDEN_PREFIXES = (
    "cctv_forensics.m1_ingest",
    "cctv_forensics.m2_integrity",
    "cctv_forensics.m3_engine",
    "cctv_forensics.m4_geometry",  # legacy M4, frozen for this standalone effort
    "cctv_forensics.api",
    "cctv_forensics.database",
    "cctv_forensics.plugins",
)


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    detail: str


def _is_forbidden(module: str) -> bool:
    return any(module == prefix or module.startswith(prefix + ".") for prefix in FORBIDDEN_PREFIXES)


def _source_files(root: Path) -> Iterable[Path]:
    if root.is_file() and root.suffix == ".py":
        yield root
        return
    for path in sorted(root.rglob("*.py")):
        if any(part in {"__pycache__", ".git"} for part in path.parts):
            continue
        yield path


def scan_imports(root: Path) -> list[Violation]:
    """Return forbidden static imports and unsafe/unresolved dynamic imports."""
    root = Path(root)
    violations: list[Violation] = []
    for path in _source_files(root):
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as exc:
            violations.append(Violation(str(path), 1, f"source cannot be checked: {type(exc).__name__}"))
            continue

        aliases: set[str] = set()
        importlib_aliases: set[str] = {"importlib"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    if item.name == "importlib":
                        importlib_aliases.add(item.asname or "importlib")
            elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
                for item in node.names:
                    if item.name == "import_module":
                        aliases.add(item.asname or item.name)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    if _is_forbidden(item.name):
                        violations.append(Violation(str(path), node.lineno, f"forbidden import: {item.name}"))
            elif isinstance(node, ast.ImportFrom):
                if node.module and _is_forbidden(node.module):
                    violations.append(Violation(str(path), node.lineno, f"forbidden import from: {node.module}"))
            elif isinstance(node, ast.Call):
                function = node.func
                is_dynamic = isinstance(function, ast.Name) and function.id == "__import__"
                if isinstance(function, ast.Attribute) and function.attr == "__import__":
                    is_dynamic = True
                if isinstance(function, ast.Name) and function.id in aliases:
                    is_dynamic = True
                if isinstance(function, ast.Attribute) and function.attr == "import_module":
                    if isinstance(function.value, ast.Name) and function.value.id in importlib_aliases:
                        is_dynamic = True
                if not is_dynamic:
                    continue
                target = node.args[0] if node.args else None
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    if _is_forbidden(target.value):
                        violations.append(Violation(str(path), node.lineno, f"forbidden dynamic import: {target.value}"))
                else:
                    violations.append(Violation(str(path), node.lineno, "unresolved dynamic import is forbidden"))
    return violations
