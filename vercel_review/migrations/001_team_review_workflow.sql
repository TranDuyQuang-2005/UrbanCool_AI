BEGIN;

CREATE TABLE IF NOT EXISTS review_users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('ADMIN', 'REVIEWER')),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    created_by TEXT
);

CREATE TABLE IF NOT EXISTS review_sessions (
    session_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES review_users(user_id),
    csrf_hash TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    expires_at_utc TEXT NOT NULL,
    revoked_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS sample_assignments (
    sample_id TEXT PRIMARY KEY,
    reviewer_id TEXT NOT NULL REFERENCES review_users(user_id),
    status TEXT NOT NULL CHECK (status IN (
        'ASSIGNED', 'IN_REVIEW', 'PENDING_APPROVAL', 'RETURNED', 'APPROVED'
    )),
    revision BIGINT NOT NULL DEFAULT 1,
    assigned_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    assigned_by TEXT NOT NULL REFERENCES review_users(user_id)
);

CREATE TABLE IF NOT EXISTS assignment_history (
    history_id BIGSERIAL PRIMARY KEY,
    sample_id TEXT NOT NULL,
    reviewer_id TEXT,
    action TEXT NOT NULL,
    actor_user_id TEXT NOT NULL,
    saved_at_utc TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_submissions (
    submission_id TEXT PRIMARY KEY,
    sample_id TEXT NOT NULL UNIQUE,
    reviewer_id TEXT NOT NULL REFERENCES review_users(user_id),
    status TEXT NOT NULL CHECK (status IN ('DRAFT', 'SUBMITTED', 'RETURNED', 'APPROVED')),
    review_type TEXT NOT NULL,
    confidence TEXT,
    scene_id TEXT NOT NULL,
    primary_label TEXT,
    secondary_labels_json TEXT NOT NULL DEFAULT '[]',
    class_fractions_json TEXT NOT NULL DEFAULT '{}',
    uncertain BOOLEAN NOT NULL DEFAULT FALSE,
    mixed_cover BOOLEAN NOT NULL DEFAULT FALSE,
    notes TEXT NOT NULL DEFAULT '',
    quality_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    reference_revealed BOOLEAN NOT NULL DEFAULT FALSE,
    admin_feedback TEXT NOT NULL DEFAULT '',
    revision BIGINT NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    submitted_at_utc TEXT,
    decided_at_utc TEXT,
    decided_by TEXT
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id BIGSERIAL PRIMARY KEY,
    actor_user_id TEXT,
    event_type TEXT NOT NULL,
    sample_id TEXT,
    occurred_at_utc TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON review_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_assignments_reviewer_status ON sample_assignments(reviewer_id, status);
CREATE INDEX IF NOT EXISTS idx_submissions_status ON review_submissions(status);
CREATE INDEX IF NOT EXISTS idx_audit_sample_time ON audit_events(sample_id, occurred_at_utc);

COMMIT;
