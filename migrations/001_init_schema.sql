BEGIN;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS knowledge_rules (
    rule_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    section TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT,
    effective_from DATE,
    effective_to DATE,
    region TEXT NOT NULL,
    category TEXT NOT NULL,
    allowed_roles TEXT[] NOT NULL,
    sha256 TEXT NOT NULL,
    parent_section TEXT NOT NULL DEFAULT '',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    date_expression_note TEXT NOT NULL DEFAULT '',
    exact_identifiers TEXT[] NOT NULL,
    embedding vector(1024) NOT NULL
);
CREATE INDEX IF NOT EXISTS rules_status ON knowledge_rules (status);
CREATE INDEX IF NOT EXISTS rules_dates ON knowledge_rules (effective_from, effective_to);
CREATE INDEX IF NOT EXISTS rules_scope ON knowledge_rules (region, category);
CREATE INDEX IF NOT EXISTS rules_exact ON knowledge_rules USING GIN (exact_identifiers);
CREATE INDEX IF NOT EXISTS rules_roles ON knowledge_rules USING GIN (allowed_roles);

CREATE TABLE IF NOT EXISTS supply_chain_drafts (
    idempotency_key TEXT PRIMARY KEY,
    sku_key TEXT NOT NULL,
    as_of DATE NOT NULL,
    recommended_qty BIGINT NOT NULL,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS purchase_orders (
    po_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    supplier_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS control_plane_ledger (
    entry_id TEXT PRIMARY KEY,
    policy_version TEXT NOT NULL CHECK (btrim(policy_version) <> ''),
    action_type TEXT NOT NULL,
    decision TEXT NOT NULL,
    actor_role TEXT,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rma_records (
    rma_id TEXT PRIMARY KEY,
    order_no TEXT NOT NULL,
    return_no TEXT NOT NULL,
    stage TEXT NOT NULL,
    sku TEXT NOT NULL,
    requested_qty BIGINT NOT NULL,
    received_qty BIGINT NOT NULL,
    restock_qty BIGINT NOT NULL,
    refund_amount_cents BIGINT,
    refund_currency TEXT,
    refund_executed BOOLEAN NOT NULL,
    ticket_closed BOOLEAN NOT NULL,
    inspection_record TEXT NOT NULL,
    CHECK ((refund_amount_cents IS NULL) = (refund_currency IS NULL))
);
CREATE INDEX IF NOT EXISTS rma_order ON rma_records (order_no);
CREATE TABLE IF NOT EXISTS service_conversation_turns (
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    redacted_user_text TEXT NOT NULL,
    handoff_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, turn_index)
);
COMMIT;
