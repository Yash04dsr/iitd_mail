-- OCS Manage Recruiter portal schema. No IITD/OCS/desk password columns.

CREATE TABLE IF NOT EXISTS users (
    email TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'ctm',
    title TEXT NOT NULL DEFAULT '',
    iitd_login TEXT NOT NULL DEFAULT '',
    ocs_username TEXT NOT NULL DEFAULT '',
    phone TEXT NOT NULL DEFAULT '',
    linkedin TEXT NOT NULL DEFAULT '',
    password_hash TEXT,
    onboarded BOOLEAN NOT NULL DEFAULT FALSE,
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS companies (
    company_key TEXT PRIMARY KEY,
    display TEXT NOT NULL DEFAULT '',
    relationship TEXT NOT NULL DEFAULT 'standard',
    note TEXT NOT NULL DEFAULT '',
    do_not_nudge BOOLEAN NOT NULL DEFAULT FALSE,
    preferred_email TEXT NOT NULL DEFAULT '',
    outreach_status TEXT NOT NULL DEFAULT 'not_started',
    outreach_remarks TEXT NOT NULL DEFAULT '',
    outreach_by TEXT NOT NULL DEFAULT '',
    outreach_by_name TEXT NOT NULL DEFAULT '',
    outreach_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS assignments (
    recruiter_email TEXT PRIMARY KEY,
    ctm TEXT NOT NULL DEFAULT '',
    assigned_at TEXT NOT NULL DEFAULT '',
    assigned_by TEXT NOT NULL DEFAULT '',
    company_key TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS invites (
    token TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'ctm'
);

CREATE TABLE IF NOT EXISTS ledger (
    id BIGSERIAL PRIMARY KEY,
    email TEXT NOT NULL DEFAULT '',
    company_key TEXT NOT NULL DEFAULT '',
    company_name TEXT NOT NULL DEFAULT '',
    sent_at TEXT NOT NULL DEFAULT '',
    sent_by TEXT NOT NULL DEFAULT '',
    sent_by_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    from_addr TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS ledger_email_idx ON ledger (email);
CREATE INDEX IF NOT EXISTS ledger_company_idx ON ledger (company_key);
CREATE INDEX IF NOT EXISTS ledger_sent_email_idx ON ledger (email) WHERE status = 'sent';
CREATE INDEX IF NOT EXISTS ledger_sent_company_idx ON ledger (company_key) WHERE status = 'sent';

CREATE TABLE IF NOT EXISTS audit (
    id BIGSERIAL PRIMARY KEY,
    at TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS mailbox (
    id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    from_address TEXT NOT NULL DEFAULT '',
    smtp_login TEXT NOT NULL DEFAULT '',
    linked_by TEXT NOT NULL DEFAULT '',
    linked_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS ocs_settings (
    id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    username TEXT NOT NULL DEFAULT '',
    linked_by TEXT NOT NULL DEFAULT '',
    linked_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value JSONB NOT NULL DEFAULT '{}'::jsonb
);

INSERT INTO mailbox (id) VALUES (1) ON CONFLICT (id) DO NOTHING;
INSERT INTO ocs_settings (id) VALUES (1) ON CONFLICT (id) DO NOTHING;
INSERT INTO app_meta (key, value) VALUES ('rr_index', '0'::jsonb) ON CONFLICT (key) DO NOTHING;
INSERT INTO app_meta (key, value) VALUES ('daily', '{}'::jsonb) ON CONFLICT (key) DO NOTHING;
