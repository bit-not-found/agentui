-- Persistent per-conversation Todo List Manager for long-running tasks and multi-query research.
-- Automatically cleaned up via ON DELETE CASCADE when a conversation (or Incognito chat) is deleted.

CREATE TABLE IF NOT EXISTS conversation_todos (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT    NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    item_num        INTEGER NOT NULL,
    text            TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'pending',
    done            INTEGER NOT NULL DEFAULT 0,
    emoji           TEXT    NOT NULL DEFAULT '⏳',
    notes           TEXT    NOT NULL DEFAULT '',
    source          TEXT    NOT NULL DEFAULT 'agent',
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    UNIQUE (conversation_id, item_num)
);

CREATE INDEX IF NOT EXISTS idx_conversation_todos_conv
    ON conversation_todos (conversation_id, item_num ASC);
