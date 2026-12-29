CREATE TABLE IF NOT EXISTS procurement_stock (
    sku TEXT PRIMARY KEY, source TEXT NOT NULL, payload JSONB NOT NULL,
    sort_order INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS purchase_plans (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_key TEXT NOT NULL,
    preview TEXT UNIQUE, payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (owner, request_key)
);

CREATE TABLE IF NOT EXISTS purchase_runs (
    run_id TEXT PRIMARY KEY, approval_id TEXT UNIQUE NOT NULL,
    plan_id TEXT NOT NULL REFERENCES purchase_plans(id)
);

CREATE TABLE IF NOT EXISTS standalone_purchase_executions (
    run_id TEXT PRIMARY KEY, approval_id TEXT UNIQUE NOT NULL,
    po_id TEXT UNIQUE, payload JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE standalone_purchase_executions ALTER COLUMN po_id DROP NOT NULL;

CREATE TABLE IF NOT EXISTS procurement_previews (
    preview_id TEXT PRIMARY KEY, owner TEXT NOT NULL, payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS procurement_previews_owner_created
    ON procurement_previews (owner, created_at DESC);

CREATE TABLE IF NOT EXISTS operations_events (
    dataset TEXT NOT NULL, store TEXT NOT NULL, kind TEXT NOT NULL, item TEXT NOT NULL,
    version INTEGER NOT NULL, event JSONB NOT NULL,
    PRIMARY KEY (dataset, store, kind, item, version)
);
CREATE INDEX IF NOT EXISTS operations_events_kind ON operations_events (dataset, store, kind);

CREATE TABLE IF NOT EXISTS support_cases (
    owner TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
    updated TIMESTAMPTZ NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL,
    return_no TEXT, conversation_id TEXT NOT NULL DEFAULT '',
    complaint_id TEXT NOT NULL DEFAULT '', order_no TEXT NOT NULL DEFAULT '',
    summary JSONB NOT NULL, PRIMARY KEY (owner, id), UNIQUE (owner, return_no)
);
CREATE INDEX IF NOT EXISTS support_cases_recent ON support_cases (owner, kind, updated DESC, id DESC);
CREATE INDEX IF NOT EXISTS support_cases_conversation ON support_cases (owner, conversation_id);
CREATE INDEX IF NOT EXISTS support_cases_complaint ON support_cases (owner, complaint_id);

CREATE TABLE IF NOT EXISTS support_events (
    owner TEXT NOT NULL, id TEXT NOT NULL, revision INTEGER NOT NULL,
    request_id TEXT NOT NULL, fingerprint TEXT NOT NULL, event JSONB NOT NULL,
    PRIMARY KEY (owner, id, revision), UNIQUE (owner, request_id)
);

CREATE TABLE IF NOT EXISTS support_orders (
    owner TEXT NOT NULL, root TEXT NOT NULL, order_no TEXT NOT NULL,
    PRIMARY KEY (owner, root)
);

CREATE TABLE IF NOT EXISTS research_history (
    owner TEXT NOT NULL, record_id TEXT NOT NULL, created TIMESTAMPTZ NOT NULL,
    query TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, market TEXT NOT NULL,
    snapshot JSONB NOT NULL, PRIMARY KEY (owner, record_id)
);
CREATE INDEX IF NOT EXISTS research_history_recent ON research_history (owner, created DESC, record_id DESC);

ALTER TABLE rma_records ADD COLUMN IF NOT EXISTS owner TEXT;
CREATE INDEX IF NOT EXISTS rma_owner_order ON rma_records (owner, order_no) WHERE owner IS NOT NULL;

ALTER TABLE service_conversation_turns ADD COLUMN IF NOT EXISTS owner TEXT;
CREATE INDEX IF NOT EXISTS service_turns_owner_session
    ON service_conversation_turns (owner, session_id, turn_index) WHERE owner IS NOT NULL;
