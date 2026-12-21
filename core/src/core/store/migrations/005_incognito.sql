-- Ephemeral Incognito Mode flag for zero-trace conversations purged on close/restart.

ALTER TABLE conversations ADD COLUMN incognito INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_conversations_incognito
    ON conversations (incognito, updated_at DESC);
