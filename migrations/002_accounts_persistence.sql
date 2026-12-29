CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE CHECK (username <> '' AND username = btrim(username)),
    display_name TEXT NOT NULL,
    account_type TEXT NOT NULL CHECK (account_type IN ('business', 'admin', 'maintainer')),
    password_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL,
    granted_features TEXT[] NOT NULL,
    approver_roles TEXT[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    CHECK (account_type = 'business' OR
           (cardinality(granted_features) = 0 AND cardinality(approver_roles) = 0))
);

CREATE TABLE IF NOT EXISTS account_sessions (
    token_hash TEXT PRIMARY KEY CHECK (length(token_hash) = 64),
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    audience TEXT NOT NULL CHECK (audience IN ('workbench', 'embedded')),
    expires_at TIMESTAMPTZ NOT NULL,
    revoked BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS active_account_sessions
    ON account_sessions (account_id, expires_at) WHERE NOT revoked;

CREATE TABLE IF NOT EXISTS account_audit_entries (
    entry_id TEXT PRIMARY KEY,
    actor_account_id TEXT NOT NULL REFERENCES accounts(account_id),
    target_account_id TEXT NOT NULL REFERENCES accounts(account_id),
    action TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS account_audit_recent
    ON account_audit_entries (created_at DESC, entry_id DESC);

CREATE TABLE IF NOT EXISTS account_login_attempts (
    username_digest TEXT PRIMARY KEY CHECK (length(username_digest) = 64),
    failures TIMESTAMPTZ[] NOT NULL CHECK (cardinality(failures) BETWEEN 1 AND 5),
    locked_until TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS account_attempt_expiry ON account_login_attempts (locked_until);
