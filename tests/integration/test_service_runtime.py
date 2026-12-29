"""Offline integration checks for the explicitly configured service worker."""

from dataclasses import replace
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr, TypeAdapter
from typer.testing import CliRunner

from jun_commerce.config import Settings
from jun_commerce.domain.service_compliance import KnowledgeRule, MatchChannel, SearchQuery
from jun_commerce.domain.shared.control_plane import Role
from jun_commerce.infrastructure.erp import ERPStubAdapter
from jun_commerce.infrastructure.erp.refund_evidence import ERPRefundEvidenceAdapter
from jun_commerce.infrastructure.knowledge import (
    HttpEmbeddingAdapter,
    LocalHybridKnowledgeStore,
    load_golden_knowledge_rules,
)
from jun_commerce.infrastructure.llm.openai_compatible import OpenAICompatibleLLMAdapter
from jun_commerce.infrastructure.llm.stub import StubLLMAdapter
from jun_commerce.interfaces.api.service_runtime import build_configured_service_container
from jun_commerce.interfaces.cli.main import app

KEY = SecretStr("test-configured-service")
DAY = date(2026, 6, 1)


@pytest.mark.parametrize("args", [["serve"], ["serve", "--service-from-env"], ["init-db"]])
@pytest.mark.parametrize("url", [None, " ", "postgresql://user:private-marker@127.0.0.1:1/db"])
def test_database_required_before_startup(monkeypatch, tmp_path, args, url):
    monkeypatch.chdir(tmp_path)
    if url is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", url)
    with patch("jun_commerce.interfaces.cli.main.uvicorn.run") as server:
        result = CliRunner().invoke(app, args)
    assert result.exit_code != 0 and "DATABASE_URL" in result.output
    assert "private-marker" not in result.output
    server.assert_not_called()


def test_repeated_init_db_is_safe(account_database, caplog):
    for _ in range(2):
        result = CliRunner().invoke(app, ["init-db"])
        assert result.exit_code == 0 and "初始化完成" in result.output
        assert "postgresql://" not in result.output + caplog.text
        assert "admin-demo" not in result.output + caplog.text


def test_serve_opts_in_deliberately() -> None:
    runner = CliRunner()
    with patch("jun_commerce.interfaces.cli.main.uvicorn.run") as run:
        assert runner.invoke(app, ["serve"]).exit_code == 0
        run.assert_called_once_with(
            "jun_commerce.interfaces.api.app:app", host="127.0.0.1", port=8000
        )
        run.reset_mock()
        assert runner.invoke(app, ["serve", "--service-from-env", "--port", "8080"]).exit_code == 0
        run.assert_called_once_with(
            "jun_commerce.interfaces.api.app:create_service_app",
            host="127.0.0.1",
            port=8080,
            factory=True,
        )


def test_environment_service_stays_offline_without_external_adapters() -> None:
    settings = Settings.model_construct(service_api_key=KEY)
    container = build_configured_service_container(settings)
    service = container.service_compliance_service
    assert isinstance(service.knowledge_store, LocalHybridKnowledgeStore)
    assert isinstance(service.llm, StubLLMAdapter)
    assert service.refund_evidence is None
    assert service.search_knowledge(
        "退货政策", api_key=KEY.get_secret_value(), as_of=DAY, region="US", category="electronics"
    ).hits
    assert not service.llm.calls


@pytest.mark.parametrize("provider", ["openai", "deepseek"])
def test_real_adapters_are_confined_to_customer_service(provider: str) -> None:
    settings = Settings.model_construct(
        service_api_key=KEY,
        llm_provider=provider,
        openai_api_key=SecretStr("unused-example"),
        deepseek_api_key=SecretStr("unused-example"),
        research_data_mode="http",
        erp_mode="http",
        erp_base_url="https://erp.invalid",
        erp_app_id="test",
        erp_app_secret=SecretStr("unused-erp-example"),
        service_store_name="Test Store",
    )
    with patch("jun_commerce.infrastructure.erp.jun_commerce_erp._transport") as transport:
        container = build_configured_service_container(settings)
        service = container.service_compliance_service
        assert container.erp_client is None
        assert isinstance(container.supply_chain_service.erp_port, ERPStubAdapter)
        assert isinstance(container.llm, StubLLMAdapter)
        assert isinstance(service.refund_evidence, ERPRefundEvidenceAdapter)
        assert service.order_reader is not None and service.fulfillment_reader is not None
        assert isinstance(service.llm, OpenAICompatibleLLMAdapter)
        assert service.llm.provider == provider
        assert service.query_rewriter.llm is service.llm
        assert not service.rma_repo.list_by_order("O1")
        transport.assert_not_called()


def test_acc_038_pgvector_real_rrf_read_only_per_query_and_transport_fallback() -> None:
    settings = Settings.model_construct(
        service_api_key=KEY,
        service_knowledge_mode="pgvector",
        database_url=SecretStr("postgresql://unused.invalid/db"),
        embedding_api_base_url="https://embedding.invalid",
        reranker_api_base_url="https://rerank.invalid",
    )
    base = next(rule for rule in load_golden_knowledge_rules() if rule.rule_id == "returns")
    rule = replace(base, text="paid_cents 退货政策")
    dump = TypeAdapter(KnowledgeRule).dump_python(rule, mode="json")
    conns = [MagicMock(), MagicMock()]
    for connection in conns:
        connection.__enter__.return_value = connection
        connection.execute.return_value.fetchall.return_value = [
            (dump, True, None),
            (dump, False, 0.25),
        ]
    with (
        patch(
            "jun_commerce.interfaces.api.service_runtime.open_postgres_connection",
            side_effect=conns,
        ) as connect,
        patch.object(
            HttpEmbeddingAdapter, "embed_dense", return_value=(Decimal("0.1"),) * 1024
        ) as embed,
        patch(
            "jun_commerce.infrastructure.knowledge.http_models.urlopen", side_effect=OSError()
        ) as rerank,
    ):
        service = build_configured_service_container(settings).service_compliance_service
        connect.assert_not_called()
        query = SearchQuery("paid_cents", "退货政策", ("paid_cents",), DAY, "US", "electronics")
        for connection in conns:
            trace = service.knowledge_store.search(query, actor_role=Role.CS_AGENT)
            assert trace.hits[0].match_channel is MatchChannel.HYBRID
            assert trace.hits[0].score == Decimal(1) / 61 + Decimal(1) / 61
            connection.set_read_only.assert_called_once_with(True)
            connection.execute.assert_called_once()
            assert "WITH exact AS" in connection.execute.call_args.args[0]
            connection.__exit__.assert_called_once()
        assert connect.call_count == embed.call_count == rerank.call_count == 2


def test_pg_rule_management_uses_separate_transactions() -> None:
    from jun_commerce.domain.shared.control_plane import PermissionDenied
    from jun_commerce.interfaces.api.service_runtime import knowledge_rules

    settings = Settings.model_construct(
        service_api_key=KEY,
        service_knowledge_mode="pgvector",
        database_url=SecretStr("postgresql://unused.invalid/db"),
        embedding_api_base_url="https://embedding.invalid",
    )
    search = build_configured_service_container(settings).service_compliance_service.knowledge_store
    assert not hasattr(search, "upsert_rule")
    rule = load_golden_knowledge_rules()[0]
    row = (TypeAdapter(KnowledgeRule).dump_python(rule, mode="json"),)
    with patch("jun_commerce.interfaces.api.service_runtime.open_postgres_connection") as connect:
        with (
            pytest.raises(PermissionDenied),
            knowledge_rules(search, role=Role.CS_AGENT, write=True),
        ):
            pytest.fail("write granted")
        connect.assert_not_called()
        read = connect.return_value.__enter__.return_value
        read.execute.return_value.fetchall.return_value = [row]
        read.execute.return_value.fetchone.return_value = row
        with knowledge_rules(search, role=Role.CS_AGENT) as store:
            with pytest.raises(PermissionDenied):
                store.delete_rule(rule.rule_id)
            assert store.list_rules() == (rule,)
            assert store.get_rule(rule.rule_id) == rule
        read.set_read_only.assert_called_once_with(True)
        write = MagicMock()
        connect.return_value.__enter__.return_value = write
        write.execute.return_value.fetchone.side_effect = [(rule.rule_id,), None]
        with knowledge_rules(search, role=Role.SAFETY_OFFICER, write=True) as store:
            assert store.delete_rule(rule.rule_id)
            assert not store.delete_rule(rule.rule_id)
        write.set_read_only.assert_not_called()
        assert write.execute.call_args.args[1] == (rule.rule_id,)
        assert connect.call_count == 2
