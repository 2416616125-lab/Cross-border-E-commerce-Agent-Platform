import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

ALLOWED_STDLIB_MODULES = frozenset(
    {
        "__future__",
        "abc",
        "collections",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "functools",
        "itertools",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
        "uuid",
    }
)


def _violations(tree: ast.Module, package: str) -> list[str]:
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [resolve_name("." * node.level + (node.module or ""), package)]
        else:
            continue
        for module in modules:
            root = module.split(".")[0]
            if (
                root in ALLOWED_STDLIB_MODULES
                or module == "jun_commerce.domain"
                or module.startswith("jun_commerce.domain.")
            ):
                continue
            violations.append(f"{node.lineno} imports {module}")
    return violations


def test_domain_import_boundaries():
    src = Path(__file__).resolve().parents[2] / "src"
    domain = src / "jun_commerce" / "domain"
    files = sorted(domain.rglob("*.py"))
    assert files
    violations = []
    for path in files:
        package = ".".join(path.parent.relative_to(src).parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations.extend(f"{path}:{error}" for error in _violations(tree, package))
    assert not violations, "\n".join(violations)


def test_domain_rejects_stdlib_network_imports():
    for source in (
        "from urllib.request import urlopen",
        "import http.client as client",
        "import socket",
        "from asyncio import open_connection",
        "import subprocess",
    ):
        assert _violations(ast.parse(source), "jun_commerce.domain"), source


def test_domain_rejects_stdlib_database_imports():
    for source in ("import sqlite3", "from sqlite3 import connect", "import dbm"):
        assert _violations(ast.parse(source), "jun_commerce.domain"), source


@pytest.mark.parametrize(
    "source",
    [
        "from os import popen",
        "from os import system",
        "import wsgiref.simple_server",
        "from concurrent.futures import ProcessPoolExecutor",
        "import urllib.request",
        "import sqlite3",
        "import sys",
        "import pathlib",
        "import structlog",
    ],
)
def test_domain_rejects_unlisted_imports(source):
    assert _violations(ast.parse(source), "jun_commerce.domain")


def test_domain_allows_decimal_and_datetime():
    tree = ast.parse("import decimal\nfrom datetime import datetime")
    assert not _violations(tree, "jun_commerce.domain")
