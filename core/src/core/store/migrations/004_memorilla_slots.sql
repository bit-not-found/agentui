-- Persisted learned attention weights for MEMORILLA query-dependent memory slots.

CREATE TABLE IF NOT EXISTS memory_slot_weights (
    slot_name TEXT PRIMARY KEY,
    temperature REAL NOT NULL DEFAULT 0.16,
    w_semantic REAL NOT NULL DEFAULT 0.56,
    w_lexical REAL NOT NULL DEFAULT 0.22,
    w_coverage REAL NOT NULL DEFAULT 0.17,
    w_recency REAL NOT NULL DEFAULT 0.05,
    bias REAL NOT NULL DEFAULT 0.0,
    activation_count INTEGER NOT NULL DEFAULT 0,
    reward_ema REAL NOT NULL DEFAULT 0.5,
    updated_at INTEGER NOT NULL
);
