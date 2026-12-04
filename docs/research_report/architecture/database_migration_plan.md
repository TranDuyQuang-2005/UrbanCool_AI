
# Database migration plan

The SQL is a local proposal. G8 authorization is required before any production action. Sequence: schema review, synthetic fixture contract tests, staging database migration, rollback rehearsal, query benchmarks, immutable dataset-version load, read-only API validation, then explicit production approval. Existing PostgreSQL was not contacted or changed.
