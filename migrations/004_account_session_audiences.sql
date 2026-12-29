ALTER TABLE account_sessions DROP CONSTRAINT IF EXISTS account_sessions_audience_check;
ALTER TABLE account_sessions
    ADD CONSTRAINT account_sessions_audience_check
    CHECK (audience IN ('workbench', 'workbench-erp', 'embedded'));
