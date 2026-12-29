CREATE INDEX IF NOT EXISTS rules_embedding_hnsw ON knowledge_rules USING hnsw (embedding vector_cosine_ops);
