-- Initial schema for CV Assistant MVP
-- Run by docker-entrypoint-initdb.d on first DB startup
-- For Neon deploy: psql $DATABASE_URL < init.sql

-- Note: SQLAlchemy models will create tables via Base.metadata.create_all()
-- This file is for initial extensions / seed data only.

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- (Tables created by SQLAlchemy on app startup — see backend/models/database.py)
