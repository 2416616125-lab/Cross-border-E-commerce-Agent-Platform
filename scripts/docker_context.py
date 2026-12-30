"""Prepare and verify a minimal Docker build context on POSIX hosts."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

DEFAULT_OUTPUT = Path("/tmp/jun-commerce-docker-context")
MANIFEST = Path("BUILD_MANIFEST.json")
REQUIRED = {
    Path(p)
    for p in (
        "Dockerfile",
        "pyproject.toml",
        "uv.lock",
        "migrations/001_init_schema.sql",
        "migrations/002_accounts_persistence.sql",
        "migrations/003_unified_persistence.sql",
        "migrations/004_account_session_audiences.sql",
        "migrations/005_knowledge_hnsw_index.sql",
        "migrations/006_runtime_config.sql",
        "scripts/docker_context.py",
        "src/jun_commerce/infrastructure/repositories/accounts_postgres.py",
        "src/jun_commerce/interfaces/web/cargo.jpg",
        "src/jun_commerce/interfaces/web/workbench.css",
    )
}
EXTENSIONS = {
    Path("src/jun_commerce"): ".py",
    Path("data/golden"): ".json",
    Path("migrations"): ".sql",
}
EXCLUDED = {
    "__pycache__",
    "secrets",
    "model",
    "models",
    "checkpoints",
    "lora_weights",
    "sft_outputs",
    "wandb",
    "docs",
    "logs",
    "tmp",
    "temp",
    "output",
    "build",
    "dist",
    "htmlcov",
    "venv",
    "env",
    "tests",
    "py.typed",
}


def _allowed(path: Path, directory: bool) -> bool:
    name = path.name.casefold()
    if name.startswith(".") or name == "agents.md" or ".local." in name:
        return False
    if directory:
        if name in EXCLUDED or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", path.name):
            return False
        return any(path in p.parents for p in REQUIRED | EXTENSIONS.keys()) or any(
            path.is_relative_to(root) for root in EXTENSIONS
        )
    return path in REQUIRED or any(
        root in path.parents
        and (path.suffix == suffix or (suffix == ".py" and path.name == "py.typed"))
        for root, suffix in EXTENSIONS.items()
    )


@contextmanager
def _directory(path: Path, *, outside: int | None = None) -> Iterator[int]:
    if ".." in path.parts:
        raise ValueError("Parent traversal is not allowed")
    if sys.platform == "darwin" and path.is_relative_to("/tmp"):
        path = Path("/private/tmp") / path.relative_to("/tmp")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    # System ancestors may allow traversal without allowing directory reads.
    ancestor = path
    if outside is not None:
        ancestor = next(candidate for candidate in (path, *path.parents) if candidate.exists())
        source = os.fstat(outside)
        resolved = ancestor.resolve(strict=True)
        expected = resolved.stat()
        if os.path.samestat(expected, source):
            raise ValueError("Output must be outside the checkout")
        for parent in resolved.parents:
            with suppress(PermissionError):
                if os.path.samestat(parent.stat(), source):
                    raise ValueError("Output must be outside the checkout")

    fd = os.open(str(ancestor), flags)
    try:
        if outside is not None:
            if not os.path.samestat(os.fstat(fd), expected):
                raise ValueError("Output ancestor changed")
            for part in path.relative_to(ancestor).parts:
                _mkdir(fd, part)
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
                if os.path.samestat(os.fstat(fd), source):
                    raise ValueError("Output must be outside the checkout")
        yield fd
    finally:
        os.close(fd)


def _mkdir(parent: int, name: str) -> None:
    with suppress(FileExistsError):
        os.mkdir(name, mode=0o700, dir_fd=parent)


def _walk(parent: int, prefix: Path) -> Iterator[tuple[int, Path]]:
    for name in sorted(os.listdir(parent)):
        path = prefix / name
        if path == MANIFEST:
            continue
        mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        if stat.S_ISDIR(mode) and _allowed(path, True):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            try:
                yield from _walk(child, path)
            finally:
                os.close(child)
        elif stat.S_ISREG(mode) and _allowed(path, False):
            yield parent, path
        else:
            raise ValueError("Unexpected context entry")


@contextmanager
def _parent(root: int, path: Path) -> Iterator[int]:
    with ExitStack() as stack:
        parent = root
        for name in path.parts[:-1]:
            parent = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        yield parent


def _git(source: Path, *args: str, stdin: bytes | None = None) -> bytes:
    try:
        result = subprocess.run(["git", "-C", str(source), *args], input=stdin, capture_output=True)
    except OSError as exc:
        raise RuntimeError("Cannot run Git") from exc
    if result.returncode and not (args[0] == "check-ignore" and result.returncode == 1):
        raise RuntimeError("Git context selection failed")
    return result.stdout


def collect_approved_context_files(source: Path) -> tuple[Path, ...]:
    """Return tracked, non-ignored regular runtime files relative to the checkout."""
    if _git(source, "rev-parse", "--is-inside-work-tree").strip() != b"true":
        raise RuntimeError("Expected a Git worktree")
    tracked = _git(source, "ls-files", "-z")
    candidates = set()
    with _directory(source) as root:
        for raw in tracked.split(b"\0"):
            path = Path(os.fsdecode(raw))
            if not _allowed(path, False) or any(
                not _allowed(parent, True) for parent in path.parents if parent.parts
            ):
                continue
            # Check the working tree before asking Git about paths below possible links.
            try:
                with _parent(root, path) as parent:
                    if stat.S_ISREG(
                        os.stat(path.name, dir_fd=parent, follow_symlinks=False).st_mode
                    ):
                        with _regular(parent, path.name):
                            candidates.add(raw)
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                    raise
    ignored = _git(
        source,
        "check-ignore",
        "-z",
        "--no-index",
        "--stdin",
        stdin=b"".join(name + b"\0" for name in sorted(candidates)),
    )
    approved = {Path(os.fsdecode(name)) for name in candidates.difference(ignored.split(b"\0"))}
    if REQUIRED - approved:
        raise ValueError("Missing build metadata")
    return tuple(sorted(approved))


@contextmanager
def _regular(parent: int, name: str) -> Iterator[int]:
    if not stat.S_ISREG(os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode):
        raise ValueError("Expected a regular file")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file")
        yield fd
    finally:
        os.close(fd)


def _read(parent: int, name: str) -> bytes:
    with _regular(parent, name) as fd, os.fdopen(fd, "rb", closefd=False) as stream:
        return stream.read()


def _write(parent: int, path: Path, data: bytes) -> None:
    if len(path.parts) > 1:
        name = path.parts[0]
        _mkdir(parent, name)
        child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        try:
            _write(child, path.relative_to(name), data)
        finally:
            os.close(child)
        return
    fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def _inventory(root: int) -> dict[str, str]:
    files = {}
    for parent, path in _walk(root, Path()):
        data = _read(parent, path.name)
        files[path.as_posix()] = hashlib.sha256(data).hexdigest()
    if not all(p.as_posix() in files for p in REQUIRED):
        raise ValueError("Missing build metadata")
    return files


def stage_docker_context(source: Path, output: Path) -> dict[str, str]:
    approved = collect_approved_context_files(source)
    with _directory(source) as root:
        if output.absolute().is_relative_to(source.absolute()) or output.resolve(
            strict=False
        ).is_relative_to(source.resolve()):
            raise ValueError("Output must be outside the checkout")
        with _directory(output, outside=root) as target:
            info = os.fstat(target)
            if info.st_uid != os.geteuid() or info.st_mode & 0o022:
                raise ValueError("Output must be owned by the caller and protected from writes")
            if os.listdir(target):
                raise ValueError("Output must be empty")
            files = {}
            for path in approved:
                with _parent(root, path) as parent:
                    data = _read(parent, path.name)
                _write(target, path, data)
                files[path.as_posix()] = hashlib.sha256(data).hexdigest()
            _write(target, MANIFEST, json.dumps({"files": files}, sort_keys=True).encode())
    verify_staged_context(output)
    return files


def verify_staged_context(context_dir: Path) -> None:
    with _directory(context_dir) as root:
        expected = json.loads(_read(root, MANIFEST.name))
        if expected != {"files": _inventory(root)}:
            raise ValueError("Build manifest mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        if args.verify:
            verify_staged_context(args.source)
        else:
            stage_docker_context(args.source, args.output)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(f"Context check failed ({type(exc).__name__})")


if __name__ == "__main__":
    main()
