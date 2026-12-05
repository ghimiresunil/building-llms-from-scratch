"""Every module, class and function docstring fits on one line (see CONTRIBUTING.md)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOLDERS = ("config", "data_loader", "scripts", "src", "tests")


def test_docstrings_are_one_line() -> None:
    offenders = []
    for folder in FOLDERS:
        for path in sorted((REPO / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                kinds = (
                    ast.Module,
                    ast.ClassDef,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                )
                if not isinstance(node, kinds) or ast.get_docstring(node) is None:
                    continue
                doc = node.body[0]
                if doc.end_lineno != doc.lineno:
                    offenders.append(f"{path.relative_to(REPO)}:{doc.lineno}")
    assert not offenders, "multi-line docstrings: " + ", ".join(offenders)
