import hashlib
import json
import os
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

API = "http://127.0.0.1:8000"
ERP = "https://erp.invalid"
DSN = "postgresql://probe:synthetic-pass@localhost/test"
HEALTH = {"status": "ok", "golden_ready": True, "tools_count": 25}
TOOLS = {"tools": [{"name": str(i)} for i in range(25)]}
PATHS = ["/api/v1/" + name for name in ("products", "inventory", "suppliers", "sales-report")]


@pytest.fixture
def smoke(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.setenv("DATABASE_URL", DSN)
    monkeypatch.setenv("ERP_ACCESS_TOKEN", "synthetic-token")
    import smoke_stack

    return smoke_stack


def summary(capsys: pytest.CaptureFixture[str], ok: bool) -> list[dict[str, object]]:
    captured = capsys.readouterr()
    assert not captured.err
    assert "synthetic-" not in captured.out
    assert "://" not in captured.out
    result = json.loads(captured.out)
    assert result["ok"] is ok
    return result["checks"]


@pytest.mark.parametrize(
    ("status", "health", "tools"),
    [
        (503, HEALTH, TOOLS),
        (302, HEALTH, TOOLS),
        (200, [], TOOLS),
        (200, {**HEALTH, "status": "failed"}, TOOLS),
        (200, {**HEALTH, "golden_ready": 1}, TOOLS),
        (200, {**HEALTH, "tools_count": 24}, TOOLS),
        (200, HEALTH, {"tools": []}),
        (200, HEALTH, {"tools": [{}] * 25}),
    ],
)
def test_api_failure(
    smoke: ModuleType,
    capsys: pytest.CaptureFixture[str],
    status: int,
    health: object,
    tools: object,
) -> None:
    calls = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path == "/health":
            return httpx.Response(status, json=health, headers={"Location": "/redirect"})
        return httpx.Response(200, json=tools)

    assert smoke.main(["--api-url", API], transport=httpx.MockTransport(handle)) == 1
    assert calls == (
        ["/health", "/api/v1/tools"] if health is HEALTH and status == 200 else ["/health"]
    )
    assert summary(capsys, False) == [{"name": "api", "ok": False}]


@pytest.mark.parametrize("option", ["--api-url", "--erp-url"])
@pytest.mark.parametrize(
    "url",
    [
        "http://outside.invalid",
        "http://localhost:080",
        "https://example.invalid:",
        "https://example.invalid:65536",
        "http://[::1]:+80",
        "https://user:synthetic-pass@example.invalid",
    ],
)
def test_reject_before_send(
    smoke: ModuleType, capsys: pytest.CaptureFixture[str], option: str, url: str
) -> None:
    handler = MagicMock()
    assert smoke.main([option, url], transport=httpx.MockTransport(handler)) == 1
    handler.assert_not_called()
    summary(capsys, False)


@pytest.fixture
def db(smoke: ModuleType, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    conn = MagicMock()
    conn.__enter__.return_value = conn
    conn.execute.return_value.fetchone.return_value = (1,)
    conn.execute.return_value.fetchall.return_value = [(table,) for table in smoke.TABLES]
    monkeypatch.setattr(smoke, "open_postgres_connection", MagicMock(return_value=conn))
    return conn


@pytest.mark.parametrize("missing", ["extension", "table"])
def test_missing_schema(
    smoke: ModuleType, db: MagicMock, missing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    if missing == "extension":
        db.execute.return_value.fetchone.return_value = None
    else:
        db.execute.return_value.fetchall.return_value.pop()
    assert smoke.main(["--check-database"]) == 1
    assert summary(capsys, False) == [{"name": "database", "ok": False}]


def test_stack(smoke: ModuleType, db: MagicMock, capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[httpx.Request] = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        bodies = {
            "/health": HEALTH,
            "/api/v1/tools": TOOLS,
            PATHS[-1]: {"metrics": [["sales", "1", "USD"]], "summary": {}},
        }
        return httpx.Response(200, json=bodies.get(req.url.path, {"items": [{}]}))

    args = ["--api-url", API, "--check-database", "--erp-url", ERP]
    assert smoke.main(args, transport=httpx.MockTransport(handle)) == 0
    assert summary(capsys, True) == [
        {"name": name, "ok": True} for name in ("api", "database", "erp")
    ]
    assert [r.url.path for r in calls] == ["/health", "/api/v1/tools", *PATHS]
    assert all(r.method == "GET" and not r.content for r in calls)
    assert all("authorization" not in r.headers for r in calls[:2])
    assert all(r.headers["authorization"] == "Bearer synthetic-token" for r in calls[2:])
    smoke.open_postgres_connection.assert_called_once_with(DSN)
    db.set_read_only.assert_called_once_with(True)
    assert db.method_calls[0][0] == "set_read_only"
    assert db.execute.call_count == 2
    assert all(call.args[0].startswith("SELECT ") for call in db.execute.call_args_list)


@pytest.mark.parametrize("redirect", [True, False])
def test_erp_failure(smoke: ModuleType, capsys: pytest.CaptureFixture[str], redirect: bool) -> None:
    calls = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if redirect:
            return httpx.Response(307, headers={"Location": "https://other.invalid/"})
        if req.url.path == PATHS[-1]:
            return httpx.Response(200, json={"metrics": [{}], "summary": {}})
        return httpx.Response(200, json={"items": []})

    assert smoke.main(["--erp-url", ERP], transport=httpx.MockTransport(handle)) == 1
    assert calls == [("GET", path) for path in (PATHS[:1] if redirect else PATHS)]
    summary(capsys, False)


def test_no_token_no_post(
    smoke: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ERP_ACCESS_TOKEN")
    handler = MagicMock()
    assert smoke.main(["--erp-url", ERP], transport=httpx.MockTransport(handler)) == 1
    handler.assert_not_called()
    summary(capsys, False)


def test_error_redaction(
    smoke: ModuleType, db: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    db.execute.side_effect = RuntimeError(DSN)
    handler = MagicMock(side_effect=RuntimeError("synthetic-secret synthetic-token"))
    args = ["--check-database", "--erp-url", ERP]
    assert smoke.main(args, transport=httpx.MockTransport(handler)) == 1
    handler.assert_called_once()
    assert len(summary(capsys, False)) == 2


@pytest.mark.parametrize(
    "flag",
    ["--database-url", "--erp-app-secret", "--erp-access-token", "--erp-app-id", "--unknown"],
)
def test_reject_secret_arguments(
    smoke: ModuleType, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        smoke.main([flag, "synthetic-secret"])
    assert exc.value.code == 1
    assert summary(capsys, False) == []


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_database_url(
    smoke: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str | None,
) -> None:
    if value is None:
        monkeypatch.delenv("DATABASE_URL")
    else:
        monkeypatch.setenv("DATABASE_URL", value)
    connect = MagicMock()
    monkeypatch.setattr(smoke, "open_postgres_connection", connect)
    assert smoke.main(["--check-database"]) == 1
    connect.assert_not_called()
    assert summary(capsys, False) == [{"name": "database", "ok": False}]


def _docker_matches(pattern: list[str], path: list[str]) -> bool:
    # Matching an ancestor directory also matches everything below it.
    if not pattern:
        return True
    if pattern[0] == "**":
        return any(_docker_matches(pattern[1:], path[i:]) for i in range(len(path) + 1))
    return (
        bool(path) and fnmatchcase(path[0], pattern[0]) and _docker_matches(pattern[1:], path[1:])
    )


def _docker_includes(rules: list[str], path: str) -> bool:
    included = True
    for rule in rules:
        pattern = rule.removeprefix("!").strip("/")
        if _docker_matches(pattern.split("/"), path.split("/")):
            included = rule.startswith("!")
    return included


REQUIRED_POSTGRES_FILES = (
    "migrations/001_init_schema.sql",
    "migrations/002_accounts_persistence.sql",
    "migrations/003_unified_persistence.sql",
    "migrations/004_account_session_audiences.sql",
    "migrations/005_knowledge_hnsw_index.sql",
    "migrations/006_runtime_config.sql",
    "src/jun_commerce/infrastructure/repositories/accounts_postgres.py",
)


def test_recursive_docker_exclusions() -> None:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    rules = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    assert rules[0] == "**"
    for path in (
        "pyproject.toml",
        "uv.lock",
        "src/jun_commerce/config.py",
        "src/jun_commerce/interfaces/api/app.py",
        "src/jun_commerce/py.typed",
        "data/golden/accounts.json",
        "data/golden/service_compliance/knowledge.json",
        *REQUIRED_POSTGRES_FILES,
    ):
        assert _docker_includes(rules, path), path

    for path in (
        "src/jun_commerce/secrets/probe.json",
        "src/jun_commerce/secrets/probe.py",
        "data/golden/models/probe.h5",
        "data/golden/models/probe.json",
        "migrations/probe.local.md",
        "migrations/probe.local.sql",
        "src/jun_commerce/probe.pem",
        "src/jun_commerce/probe.key",
        "src/jun_commerce/probe.safetensors",
        "data/golden/AGENTS.md",
        "src/jun_commerce/.env",
        "src/jun_commerce/.env.local",
        "src/jun_commerce/.env.local.py",
        "docs/spec.md",
        "model/weights.bin",
        "tests/unit/test_smoke_stack.py",
        "src/jun_commerce/__pycache__/config.cpython-312.pyc",
        "migrations/nested/probe.sql",
        "other/src/probe.py",
    ):
        assert not _docker_includes(rules, path), path

    # Exercise directory exclusions with files that would otherwise be allowed.
    for directory in (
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
        "__pycache__",
        ".venv",
        "venv",
        "env",
    ):
        for path in (f"src/pkg/{directory}/nested/probe.py", f"data/golden/{directory}/probe.json"):
            assert not _docker_includes(rules, path), path


def test_compose_ports_are_loopback_only() -> None:
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    assert services["web"]["network_mode"] == "service:api"
    assert "ports" not in services["web"]
    assert set(services["api"]["ports"]) == {
        "127.0.0.1:${API_PORT:-8000}:8000",
        "127.0.0.1:${WEB_PORT:-8501}:8501",
    }
    assert services["api"]["environment"]["RESEARCH_DATA_MODE"] == "http"
    for service in ("postgres", "api", "web"):
        ports = services["api" if service == "web" else service]["ports"]
        assert ports
        assert all(port.startswith("127.0.0.1:") for port in ports)
        if service != "postgres":
            assert services[service]["profiles"] == ["app"]
            assert services[service]["build"]["context"] == (
                "${DOCKER_BUILD_CONTEXT:-/tmp/jun-commerce-docker-context}"
            )


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import docker_context

    return docker_context


APPROVED = {
    "Dockerfile",
    "pyproject.toml",
    "uv.lock",
    "scripts/docker_context.py",
    "src/jun_commerce/interfaces/web/cargo.jpg",
    "src/jun_commerce/interfaces/web/workbench.css",
    "src/jun_commerce/config.py",
    "src/jun_commerce/py.typed",
    "src/jun_commerce/interfaces/api/app.py",
    "data/golden/accounts.json",
    "data/golden/nested/catalog.json",
    "data/golden/2a-B_c/sample.json",
    *REQUIRED_POSTGRES_FILES,
}
PROBES = (
    "src/jun_commerce/interfaces/web/private.jpg",
    "src/jun_commerce/interfaces/web/local.css",
    "src/jun_commerce/cache.pyc/probe.py",
    "data/golden/backup~/credentials.json",
    "migrations/dump.swp/probe.sql",
    "data/golden/private/catalog.json",
    "src/jun_commerce/ignored.py",
    "migrations/équipe/probe.sql",
    "src/jun_commerce/_hidden/probe.py",
    "data/golden/other+dir/probe.json",
    "src/jun_commerce/pkg/cache.py/probe.pem",
    "data/golden/archive.json/probe.safetensors",
    "migrations/archive.sql/probe.key",
    "src/jun_commerce/pkg/archive.egg/probe.py",
    "data/golden/archive.key/probe.json",
    "src/jun_commerce/pkg/cache.py/probe.py",
    "data/golden/archive.json/probe.json",
    "migrations/archive.sql/probe.sql",
    "src/jun_commerce/secrets/probe.json",
    "src/jun_commerce/secrets/probe.py",
    "data/golden/models/probe.h5",
    "data/golden/models/probe.json",
    "migrations/probe.local.md",
    "migrations/probe.local.sql",
    "src/jun_commerce/.env",
    "src/jun_commerce/.envrc.py",
    "data/golden/AGENTS.md",
    "src/jun_commerce/probe.pem",
    "src/jun_commerce/probe.safetensors",
    "src/jun_commerce/build/probe.py",
    "data/golden/.pytest_cache/probe.json",
    "src/jun_commerce/a..b/probe.py",
    "src/jun_commerce/deep/archive.PFX/sub/probe.py",
    "src/other/probe.py",
    "data/golden/tests/probe.json",
    "migrations/backup.SQL",
)


def put(root: Path, name: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(name)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    source = tmp_path / "checkout"
    for name in APPROVED:
        put(source, name)
    (source / ".gitignore").write_text(
        "*.pyc\n*~\n*.swp\nsecrets/\nmodels/\n*.pem\n*.key\n*.safetensors\n"
        ".env*\nAGENTS.md\n*.local.md\nprivate/\nignored.py\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)
    subprocess.run(["git", "add", ".gitignore", *sorted(APPROVED)], cwd=source, check=True)
    return source


def test_context_selection(context: ModuleType, checkout: Path, tmp_path: Path) -> None:
    for name in PROBES:
        put(checkout, name)
    replacements = ("src/jun_commerce/pipe.py", "src/jun_commerce/nested/private.py")
    for name in replacements:
        put(checkout, name)
    subprocess.run(["git", "add", "-f", *PROBES, *replacements], cwd=checkout, check=True)
    for name in ("src/jun_commerce/new.py", "data/golden/new.json", "migrations/new.sql"):
        put(checkout, name)
    (checkout / replacements[0]).rename(tmp_path / "original.py")
    (checkout / "src/jun_commerce/nested").rename(tmp_path / "external")
    package = checkout / "src/jun_commerce"
    (package / "leak.py").symlink_to(tmp_path / "external/private.py")
    (package / "nested").symlink_to(tmp_path / "external", target_is_directory=True)
    subprocess.run(["git", "add", "src/jun_commerce/leak.py"], cwd=checkout, check=True)
    os.mkfifo(package / "pipe.py")
    output = tmp_path / "context"
    assert set(context.collect_approved_context_files(checkout)) == set(map(Path, APPROVED))
    files = context.stage_docker_context(checkout, output)
    assert files == {name: hashlib.sha256(name.encode()).hexdigest() for name in APPROVED}
    assert json.loads((output / "BUILD_MANIFEST.json").read_text()) == {"files": files}
    assert all(not path.is_symlink() for path in output.rglob("*"))
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if not p.is_dir()} == (
        APPROVED | {"BUILD_MANIFEST.json"}
    )
    context.verify_staged_context(output)
    with pytest.raises(ValueError):
        context.stage_docker_context(checkout, output)
    context.verify_staged_context(output)


@pytest.mark.parametrize(
    "attack", ["extra", "edit", "link", "fifo", "forged", "cache.pyc", "backup~", "dump.swp"]
)
def test_context_tampering(
    context: ModuleType, checkout: Path, tmp_path: Path, attack: str
) -> None:
    output = tmp_path / "context"
    files = context.stage_docker_context(checkout, output)
    extra = output / "migrations/new.sql"
    if attack == "extra":
        extra.write_text("extra")
    elif attack == "edit":
        (output / "uv.lock").write_text("changed")
    elif attack == "link":
        extra.symlink_to(checkout / "uv.lock")
    elif attack == "fifo":
        os.mkfifo(extra)
    else:
        directory = "nested.db" if attack == "forged" else attack
        name = f"migrations/{directory}/probe.sql"
        put(output, name)
        files[name] = hashlib.sha256(name.encode()).hexdigest()
        (output / "BUILD_MANIFEST.json").write_text(json.dumps({"files": files}))
    with pytest.raises(ValueError):
        context.verify_staged_context(output)


def test_unsafe_output(context: ModuleType, checkout: Path, tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(checkout, target_is_directory=True)
    for parent in (checkout, alias):
        with pytest.raises((ValueError, OSError)):
            context.stage_docker_context(checkout, parent / "context")
    assert not (checkout / "context").exists()


@pytest.mark.parametrize("failure", ["non_git", "check-ignore", "untracked", "missing"])
def test_context_preflight(
    context: ModuleType,
    checkout: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    output = tmp_path / "absent/context"
    if failure == "non_git":
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
        checkout = tmp_path / "plain"
        checkout.mkdir()
    elif failure == "check-ignore":
        run = subprocess.run

        def fail_ignore(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            if "check-ignore" in args:
                return subprocess.CompletedProcess(args, 128, b"")
            return run(args, **kwargs)

        monkeypatch.setattr(subprocess, "run", fail_ignore)
    elif failure == "untracked":
        subprocess.run(
            ["git", "update-index", "--force-remove", "Dockerfile"], cwd=checkout, check=True
        )
    else:
        (checkout / "Dockerfile").rename(checkout / "other")
    with pytest.raises(ValueError if failure in {"untracked", "missing"} else RuntimeError):
        context.stage_docker_context(checkout, output)
    assert not output.parent.exists()


@pytest.mark.parametrize("name", REQUIRED_POSTGRES_FILES)
def test_build_requires_postgres_files(
    context: ModuleType, checkout: Path, tmp_path: Path, name: str
) -> None:
    (checkout / name).rename(tmp_path / "missing")
    output = tmp_path / "context"
    with pytest.raises(ValueError, match="Missing build metadata"):
        context.stage_docker_context(checkout, output)
    assert not output.exists()


@pytest.mark.parametrize("name", REQUIRED_POSTGRES_FILES)
def test_verify_requires_postgres_files(
    context: ModuleType, checkout: Path, tmp_path: Path, name: str
) -> None:
    output = tmp_path / "context"
    files = context.stage_docker_context(checkout, output)
    del files[name]
    (output / context.MANIFEST).write_text(json.dumps({"files": files}))
    with pytest.raises(ValueError, match="Build manifest mismatch"):
        context.verify_staged_context(output)

    (output / name).rename(tmp_path / "missing")
    with pytest.raises(ValueError, match="Missing build metadata"):
        context.verify_staged_context(output)


def test_repository_context(context: ModuleType) -> None:
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    if any(os.fsencode(path) not in tracked for path in context.REQUIRED):
        with pytest.raises(ValueError, match="Missing build metadata"):
            context.collect_approved_context_files(ROOT)
        return
    files = {p.as_posix() for p in context.collect_approved_context_files(ROOT)}
    assert (
        APPROVED
        - {
            "data/golden/nested/catalog.json",
            "data/golden/2a-B_c/sample.json",
            "src/jun_commerce/py.typed",
        }
        <= files
    )
    assert not files.intersection(PROBES)
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin"],
        cwd=ROOT,
        text=True,
        input="\n".join(sorted(files)) + "\n",
        capture_output=True,
    )
    assert result.returncode == 1 and not result.stdout


def test_build_verifies_before_install() -> None:
    build, runtime = (ROOT / "Dockerfile").read_text().split("\nFROM python:3.12-slim\n")
    verify = "RUN python scripts/docker_context.py --verify --source /app"
    assert "COPY BUILD_MANIFEST.json ./\nCOPY . ./\n" + verify in build
    assert build.index(verify) < build.index("RUN uv sync --frozen --no-dev")
    assert "USER juncommerce" in runtime
    assert [line.split()[-2] for line in runtime.splitlines() if line.startswith("COPY ")] == [
        "/app/.venv",
        "/app/src",
        "/app/data/golden",
        "/app/migrations",
    ]


def test_unified_tables_are_probed(smoke):
    assert {
        "procurement_stock",
        "purchase_plans",
        "purchase_runs",
        "standalone_purchase_executions",
        "procurement_previews",
        "operations_events",
        "support_cases",
        "support_events",
        "support_orders",
        "research_history",
        "runtime_config",
    } <= smoke.TABLES


def test_all_migrations_registered_in_bootstrap_and_docker_context(context: ModuleType) -> None:
    from jun_commerce.infrastructure.repositories.accounts_postgres import SCHEMA_MIGRATIONS

    sql_files = tuple(sorted(path.name for path in (ROOT / "migrations").glob("*.sql")))
    assert sql_files == SCHEMA_MIGRATIONS
    assert {Path("migrations") / name for name in sql_files} <= context.REQUIRED
