-- Persistent Latent Semantic Memory, Offline Markdown Web Archive, and Rolling History Summaries.

CREATE TABLE IF NOT EXISTS memory_documents (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,                 -- 'fact' | 'episode' | 'web_page' | 'note'
    title TEXT NOT NULL,
    source_ref TEXT NOT NULL DEFAULT '',-- URL, conversation_id, or user key
    markdown_path TEXT,                 -- Relative/absolute path to offline .md file
    conversation_id TEXT,               -- Optional originating conversation
    summary TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 1.0,
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    last_accessed_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_docs_kind_updated
    ON memory_documents (kind, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_memory_docs_source_ref
    ON memory_documents (source_ref);

CREATE INDEX IF NOT EXISTS idx_memory_docs_conversation
    ON memory_documents (conversation_id);

CREATE TABLE IF NOT EXISTS memory_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES memory_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    vector BLOB NOT NULL,               -- Packed little-endian float32 L2-normalized latent vector
    encoder_id TEXT NOT NULL,           -- e.g. 'hash-latent-v1' or 'ollama:nomic-embed-text'
    dim INTEGER NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_chunks_doc
    ON memory_chunks (document_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_memory_chunks_encoder
    ON memory_chunks (encoder_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    kind UNINDEXED,
    title,
    heading,
    content,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS conversation_summaries (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    summary_text TEXT NOT NULL,
    covered_message_count INTEGER NOT NULL DEFAULT 0,
    covered_until_message_id TEXT,
    updated_at INTEGER NOT NULL
);
