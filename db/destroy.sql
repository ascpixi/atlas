-- These queries should only be executed in a development environment.
-- Be advised that this file will drop ALL DATA related to Atlas from the database!

BEGIN;

DROP TABLE IF EXISTS atl_meta_repos CASCADE;
DROP TABLE IF EXISTS atl_accounts CASCADE;
DROP TABLE IF EXISTS atl_posts CASCADE;
DROP TABLE IF EXISTS atl_interactions CASCADE;
DROP TABLE IF EXISTS atl_follows CASCADE;

DROP TYPE IF EXISTS atl_interaction_kind_t CASCADE;

COMMIT;