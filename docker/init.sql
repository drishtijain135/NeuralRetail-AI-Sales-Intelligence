-- ═══════════════════════════════════════════════════════════════════════════
-- NeuralRetail – PostgreSQL Initialization
-- ═══════════════════════════════════════════════════════════════════════════

-- Enable extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- Create schema
CREATE SCHEMA IF NOT EXISTS neuralretail;

-- Grant permissions
GRANT ALL PRIVILEGES ON SCHEMA neuralretail TO neuralretail;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA neuralretail TO neuralretail;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA neuralretail TO neuralretail;

-- MLflow needs its own tables (handled by mlflow server init)
-- This just ensures the DB is ready
