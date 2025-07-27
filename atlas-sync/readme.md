# Atlas `sync` microservice
The `sync` microservice is a component of Atlas that synchronizes its internal database with content from the [Atmosphere](https://atproto.com/guides/glossary#atmosphere).

## Backfilling
In order to synchronize the database with historical data (because of e.g. a pause in synchronization caused by an update), the microservice performs a process referred to as *backfilling*. The database stores a list of repositories it has checked out, as well as their commit CIDs - while the first backfill process may take several days, subsequent backfill attempts should be performed much quicker.

Backfilling is usually performed in parallel with live synchronization - the synchronizer will avoid updating any repositories which have not yet been backfilled.

## Deploying
In order to run the microservice, you need the following dependencies:
- Rust (the rustup `minimal` profile is enough),
- Python.

An `ATLAS_DB_URL` environment variable should be defined, storing a PostgreSQL connection string to the target database - e.g. `postgresql://postgres:root@localhost:5432/atlas-dev`.