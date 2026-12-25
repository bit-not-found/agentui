-- Persistent PDF reading progress, per-book themes, bookmarks, and page-linked notes.

CREATE TABLE IF NOT EXISTS pdf_reading_state (
    file_id         TEXT    PRIMARY KEY REFERENCES stored_files(id) ON DELETE CASCADE,
    last_page       INTEGER NOT NULL DEFAULT 1,
    total_pages     INTEGER NOT NULL DEFAULT 0,
    scroll_ratio    REAL    NOT NULL DEFAULT 0.0,
    zoom            REAL    NOT NULL DEFAULT 1.0,
    theme           TEXT    NOT NULL DEFAULT 'scroll',
    paper_tone      TEXT    NOT NULL DEFAULT 'original',
    notebook_paper  TEXT    NOT NULL DEFAULT 'lined',
    cover_solo      INTEGER NOT NULL DEFAULT 1,
    reading_seconds INTEGER NOT NULL DEFAULT 0,
    updated_at      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS pdf_bookmarks (
    id         TEXT    PRIMARY KEY,
    file_id    TEXT    NOT NULL REFERENCES stored_files(id) ON DELETE CASCADE,
    page       INTEGER NOT NULL,
    label      TEXT    NOT NULL DEFAULT '',
    color      TEXT    NOT NULL DEFAULT 'amber',
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pdf_bookmarks_file_page
    ON pdf_bookmarks (file_id, page ASC, created_at ASC);

CREATE TABLE IF NOT EXISTS pdf_notes (
    id         TEXT    PRIMARY KEY,
    file_id    TEXT    NOT NULL REFERENCES stored_files(id) ON DELETE CASCADE,
    page       INTEGER NOT NULL DEFAULT 0,
    title      TEXT    NOT NULL DEFAULT '',
    content    TEXT    NOT NULL DEFAULT '',
    quote      TEXT    NOT NULL DEFAULT '',
    color      TEXT    NOT NULL DEFAULT 'amber',
    kind       TEXT    NOT NULL DEFAULT 'note',
    pinned     INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pdf_notes_file_page
    ON pdf_notes (file_id, pinned DESC, page ASC, updated_at DESC);
