use std::sync::Mutex;
use core::num::NonZeroUsize;

use lru::LruCache;
use tokio_postgres::{types::ToSql, Row};

use crate::atproto::{self, NormalizedAtUri};

type SqlConnection = deadpool_postgres::Object;

// The cache sizes refer to the LruCache sizes - so, "the N most popular posts/accounts to
// keep in memory". Too large of a cache will result in too much memory usage, and too small
// of a cache will result in a large amount of stress on the database (we use these translation
// functions quite frequently).
const ACCOUNT_IID_CACHE_SIZE: usize = 4096;
const POST_IID_CACHE_SIZE: usize = 4096;

fn nonzero(x: usize) -> NonZeroUsize { NonZeroUsize::new(x).unwrap() }

#[derive(Debug, ToSql)]
#[postgres(name = "atl_interaction_kind_t")]
pub enum InteractionKind {
    #[postgres(name = "like")]   Like,
    #[postgres(name = "repost")] Repost,
    #[postgres(name = "reply")]  Reply
}

/// Provides cached data to the functions that use it. If a `database` function accepts
/// a parameter of this type, it probably makes use of caching. Otherwise, the function
/// will always incur a database query.
/// 
/// The structure itself does not have to wrapped in a `Mutex` to be accessible from
/// multiple threads - all of its internal fields are thread safe, and thus, as this is
/// an opaque structure, may be shared across different threads.
pub struct DatabaseCache {
    account_iid_cache: Mutex<LruCache<String, i32>>,
    post_iid_cache: Mutex<LruCache<NormalizedAtUri, i32>>
}

impl DatabaseCache {
    pub fn new() -> Self {
        Self {
            account_iid_cache: Mutex::new(LruCache::new(nonzero(ACCOUNT_IID_CACHE_SIZE))),
            post_iid_cache: Mutex::new(LruCache::new(nonzero(POST_IID_CACHE_SIZE)))
        }
    }
}

/// Executes the given SQL statement, and returns the rows affected.
/// Used when we don't care about the result (e.g. `INSERT` queries).
pub async fn execute(db: &SqlConnection, query: &str, params: &[&(dyn ToSql + Sync)])
    -> Result<u64, tokio_postgres::Error> {
    let stmt = db.prepare_cached(query).await?;
    Ok(db.execute(&stmt, params).await?)
}

/// Executes the given SQL statement, and returns the result.
pub async fn query(db: &SqlConnection, query: &str, params: &[&(dyn ToSql + Sync)])
    -> Result<Vec<Row>, tokio_postgres::Error> {
    let stmt = db.prepare_cached(query).await?;
    Ok(db.query(&stmt, params).await?)
}

/// Executes the given SQL statement, expecting one (and only one) returned row, and
/// returns said row.
pub async fn query_one(db: &SqlConnection, query: &str, params: &[&(dyn ToSql + Sync)])
    -> Result<Row, tokio_postgres::Error> {
    let stmt = db.prepare_cached(query).await?;
    Ok(db.query_one(&stmt, params).await?)
}

/// Updates the last time an AT protocol repository was backfilled.
pub async fn update_backfill_timestamp(db: &SqlConnection, short_did: &str) -> Result<(), tokio_postgres::Error> {
    execute(
        db, "UPDATE atl_meta_repos SET backfilled_at = CURRENT_TIMESTAMP WHERE did = $1",
        &[&short_did]
    ).await?;

    Ok(())
}

/// Marks a repository as malfunctioning, preventing it from being processed in further
/// invocations of the backfiller.
pub async fn blacklist_repo(
    db: &SqlConnection,
    short_did: &str
) -> Result<(), tokio_postgres::Error> {
    execute(
        db, "UPDATE atl_meta_repos SET blacklisted = TRUE WHERE did = $1",
        &[&short_did]
    ).await?;

    Ok(())
}

/// Gets the IID for an account identified by a DID. Will cache the most popular
/// accounts via an LRU cache.
pub async fn iid_for_account(
    db: &SqlConnection,
    mut did: &str,
    cache: &DatabaseCache
) -> Result<i32, tokio_postgres::Error> {
    did = atproto::shorten_did(did);
    if let Some(v) = cache.account_iid_cache.lock().unwrap().get(did) {
        return Ok(*v);
    }

    execute(
        db, "INSERT INTO atl_accounts (did) VALUES ($1) ON CONFLICT (did) DO NOTHING",
        &[&did]
    ).await?;

    let result = query_one(
        db, "SELECT iid FROM atl_accounts WHERE did = $1",
        &[&did]
    ).await?;

    let iid: i32 = result.get(0);
    cache.account_iid_cache.lock().unwrap().put(did.to_string(), iid);
    return Ok(result.get(0));
}

/// Gets the IID for a post identified by a full, normalized AT URI. Will cache the most
/// popular posts via an LRU cache.
pub async fn iid_for_post(
    db: &SqlConnection,
    uri: &NormalizedAtUri,
    cache: &DatabaseCache
) -> Result<i32, tokio_postgres::Error> {
    if let Some(v) = cache.post_iid_cache.lock().unwrap().get(uri) {
        return Ok(*v);
    }

    let author_iid = iid_for_account(db, &uri.did, &cache).await?;

    execute(
        db, "INSERT INTO atl_posts (author_iid, rkey) VALUES ($1, $2) ON CONFLICT (author_iid, rkey) DO NOTHING",
        &[&author_iid, &uri.rkey]
    ).await?;

    let result = query_one(
        db, "SELECT iid FROM atl_posts WHERE author_iid = $1 AND rkey = $2",
        &[&author_iid, &uri.rkey]
    ).await?;

    let iid: i32 = result.get(0);
    cache.post_iid_cache.lock().unwrap().put(uri.clone(), iid);
    return Ok(result.get(0));
}
