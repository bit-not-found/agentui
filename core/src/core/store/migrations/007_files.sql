-- Persistent metadata for user-uploaded files and refined exported documents.
-- Incognito files are marked incognito=1 and wiped cleanly when incognito sessions close.

CREATE TABLE IF NOT EXISTS stored_files (
    id              TEXT    PRIMARY KEY,
    filename        TEXT    NOT NULL,
    mime_type       TEXT    NOT NULL,
    size_bytes      INTEGER NOT NULL,
    sha256          TEXT    NOT NULL,
    kind            TEXT    NOT NULL DEFAULT 'upload',
    file_format     TEXT    NOT NULL DEFAULT 'other',
    storage_path    TEXT    NOT NULL,
    extracted_text  TEXT    NOT NULL DEFAULT '',
    summary         TEXT    NOT NULL DEFAULT '',
    conversation_id TEXT    REFERENCES conversations(id) ON DELETE SET NULL,
    incognito       INTEGER NOT NULL DEFAULT 0,
    created_at      INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stored_files_kind_created
    ON stored_files (kind, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_stored_files_conv
    ON stored_files (conversation_id, created_at DESC);
