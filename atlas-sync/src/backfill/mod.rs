use crate::atproto::{self, AtprotoClient, NormalizedAtUri, RepoError};
use crate::database::{self, DatabaseCache, InteractionKind};
use crate::{continue_if_none, create_logging_shorthands, util};

use chrono::DateTime;
use deadpool_postgres::Pool;
use speedometer::Speedometer;
use libipld::{
    Ipld, Cid,
    codec::Codec,
    cbor::DagCborCodec
};

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use rand::seq::SliceRandom; // for Vec<T>.shuffle

pub mod car;
pub mod mst;

create_logging_shorthands!(($) "backfill");

/// Starts the backfill process. This function is intended to be ran from the
/// context of a thread.
pub async fn perform_backfill(
    relay_url: &String,
    plc_dir: &String,
    num_workers: i32,
    pool: &Pool,
    db_cache: &DatabaseCache
) {
    // Cache the seen repository meta table - this shouldn't get updated by any other
    // entity anyways (we should have only one backfill process!)
    let mut blacklisted_repos: HashSet<String> = HashSet::new();
    let mut seen_repos: HashMap<String, String> = HashMap::new(); // maps repo DIDs with their last commit CIDs

    { // pool connection obtained here
        let db = pool.get().await.expect("could not get a pool connection");
        let rows = db.query(
            "SELECT did, head_cid, blacklisted FROM atl_meta_repos",
            &[]
        ).await.unwrap();

        for row in rows {
            let did: String = row.get(0);
            let head_cid: String = row.get(1);
            let blacklisted: bool = row.get(2);
        
            if blacklisted {
                blacklisted_repos.insert(did);
            } else {
                seen_repos.insert(did, head_cid);
            }
        };
    } // pool connection released here

    let atp = atproto::AtprotoClient::new(relay_url);
    let discovered_count = Mutex::new(0);
    let mut repo_cursor: Option<String> = None;

    let meter = Mutex::new(Speedometer::new(Duration::from_secs(30)));
    let speed_logged_last = Mutex::new(SystemTime::now());

    let worker_shared = SharedWorkerData {
        seen_repos: Mutex::new(seen_repos),
        plc_dir_url: plc_dir.clone(),
        atp: &atp,
        db_cache
    };

    let runtime = tokio::runtime::Handle::current();

    loop {
        log_info!("Discovering repos... ({} discovered so far)", discovered_count.lock().unwrap());

        let resp = atp.list_repos(Some(1000), repo_cursor.as_deref())
            .await
            .expect("XRPC request to com.atproto.sync.listRepos failed");

        if resp.repos.len() == 0 {
            log_info!("com.atproto.sync.listRepos returned 0 repositories");
            break;
        }

        log_info!("{} more repositories to discover", resp.repos.len());

        // Select all repos *except* the ones that are inactive or were
        // blacklisted in previous backfill iterations.
        let mut repos: Vec<_> = resp.repos
            .iter()
            .filter(|x| x.active != Some(false))
            .filter(|x| !blacklisted_repos.contains(&x.did))
            .collect();

        // Shuffle the repositories around to get a fair distribution between PDSes without
        // needing to wait for ~1000 requests to the PLC directory.
        repos.shuffle(&mut rand::thread_rng());
        
        let repos = Mutex::new(repos);

        std::thread::scope(|scope| {

        for i in 0..num_workers {
            util::spawn_thread(format!("backfill-worker-{i}"), scope, || {
                let worker_shared = &worker_shared;
                let db = runtime.block_on(async {
                    pool.get().await.unwrap()
                });

                loop {
                    // Try to get the next repo from the queue
                    let repo = {
                        let mut repos = repos.lock().unwrap();
                        repos.pop()
                    };
        
                    match repo {
                        Some(repo) => {
                            runtime.block_on(async {
                                if let Err(e) = worker(repo, worker_shared, &db).await {
                                    let did = &repo.did;
                                    log_error!("error processing repo {did}: {e}");
                                    panic!("error processing repo {did}");
                                }

                                *discovered_count.lock().unwrap() += 1;

                                let mut meter = meter.lock().unwrap();
                            
                                let time_since_log = SystemTime::now().duration_since(*speed_logged_last.lock().unwrap());
                                if let Ok(time_since_log) = time_since_log {
                                    if time_since_log >= Duration::from_secs(15) {
                                        log_info!("[ {:?} repos/sec ]", meter.measure());
                                    }
                                }
                            });
                        }
                        None => {
                            log_info!("no more repos to process, terminating worker");
                            break;
                        }
                    }
                }
            }).expect(format!("Failed to spawn backfill worker #{i}").as_str());
        }

        }); // thread scope ends here

        repo_cursor = resp.cursor;
        if repo_cursor.is_none() {
            log_info!("cursor not provided - this is the last page");
            break;
        }
    }

    log_info!("done! {} repositories discovered in total.", discovered_count.lock().unwrap());
}

struct SharedWorkerData<'a> {
    seen_repos: Mutex<HashMap<String, String>>,
    plc_dir_url: String,
    atp: &'a AtprotoClient,
    db_cache: &'a database::DatabaseCache
}

async fn worker(
    repo: &atproto::Repo,
    shared: &SharedWorkerData<'_>,
    db: &deadpool_postgres::Object
) -> Result<(), Box<dyn Error>> {
    // /!\ NOTE: Repository schema/data should not be trusted, and should always be
    //           validated beforehand.

    let seen_repos = &shared.seen_repos;
    let plc_dir_url = &shared.plc_dir_url;
    let atp = shared.atp;
    let dbc = &shared.db_cache;
    
    let did= &repo.did;
    let short_did = atproto::shorten_did(did);

    // Check if we already have data about this repo in the database.
    let mut repo_seen_before = false;
    
    if let Some(repo_prev_head) = seen_repos.lock().unwrap().get(short_did) {
        // If we do, verify that we are on the latest version.
        repo_seen_before = true;

        if repo.head == *repo_prev_head {
            // This repo is up-to-date.
            database::update_backfill_timestamp(db, short_did).await?;
            return Ok(());
        }
    }

    let pds: Option<String> = if did.starts_with("did:plc") { 
        atproto::pds_for_did_plc(&did, &plc_dir_url).await.unwrap_or(None)
    } else {
        None
    };

    log_info!("downloading repo data for {did}...");

    let mut repo_data: Option<atproto::Car> = None;
    for i in 0..4 {
        let req = atproto::get_repo_data(atp, &did, pds.as_deref()).await;
        if let Ok(x) = req {
            repo_data = Some(x);
            break;
        } else {
            let err = req.unwrap_err();
            if let RepoError::Request(err) = err {
                // We tolerate network errors - the target PDS or relay might be
                // overloaded or something.
                log_warn!("error while downloading repo data: {err}");
            } else if let RepoError::Decode(err) = err {
                // ...but if we got a decode error, then something is probably wrong
                // with the actual repo, not our connection. We blacklist the
                // repo in that case.
                log_warn!("error while decoding repo {did}: {err} -- blacklisting");
                database::blacklist_repo(db, short_did).await?;
                return Ok(());
            }
        }

        if i != 3 {
            let delay = 3 * i;
            log_warn!("attempt #{i} failed for {did} - waiting {delay}s");
            std::thread::sleep(Duration::from_secs(delay));
        }
    }

    if repo_data.is_none() {
        log_error!("could not retrieve data for repo {did}! ignoring!!!");
        return Ok(());
    }
    
    log_info!("{did} downloaded; now merging...");

    // Utility macro that logs a warning message, blacklists the current repo, and returns Ok.
    macro_rules! repo_invalid {
        ($($args: tt)*) => {
            log_warn!($($args)*);
            database::blacklist_repo(db, short_did).await?;
            return Ok(());
        }
    }

    let (mut blocks, car_hdr) = repo_data.unwrap();
  
    if car_hdr.roots.len() != 1 {
        let x = car_hdr.roots.len();
        repo_invalid!("repo {did} has an unexpected number of roots ({x}) -- blacklisting");
    }

    let block_map: HashMap<&Cid, &Vec<u8>> = blocks
        .iter()
        .map( |(cid, block)| (cid, block) )
        .collect();

    let repo_root = block_map.get(&car_hdr.roots[0]);
    if repo_root.is_none() {
        repo_invalid!("could not find or decode signed commit for {did} -- blacklisting");
    }

    // https://atproto.com/specs/repository#repo-data-structure-v3
    let repo_root: Ipld = DagCborCodec.decode(repo_root.unwrap())?;

    let repo_version = car::get_int(&repo_root, &["version"]);
    if repo_version.is_none() {
        repo_invalid!("no 'version' field for {did} -- blacklisting");
    }

    let repo_version = repo_version.unwrap();
    if repo_version != 3 {
        repo_invalid!("incompatible version '{repo_version}' of {did} -- blacklisting");
    }
    
    let repo_mst_top = car::get_cid_link(&repo_root, &["data"]);
    if repo_mst_top.is_none() {
        repo_invalid!("no top MST entry (pointed to via 'data' of the repo commit)");
    }

    let repo_mst_top = repo_mst_top.unwrap();

    let mst_lookup = mst::MstLookup::new(*repo_mst_top, &block_map);
    if let Err(err) = mst_lookup {
        repo_invalid!("MST invalid for {did}: {err} -- blacklisting");
    }

    let mst_lookup = mst_lookup.unwrap();

    let this_user_iid = database::iid_for_account(db, did, dbc).await?;

    macro_rules! db_exec {
        ($query:expr, $params:expr) => { database::execute(db, $query, $params).await? };
    }

    macro_rules! db_query {
        ($query:expr, $params:expr) => { database::query(db, $query, $params).await? };
    }

    let mut prev_posts: Option<HashMap<String, i32>> = None;
    if repo_seen_before {
        db_exec!("DELETE FROM atl_interactions WHERE user_iid = $1", &[&this_user_iid]);
        db_exec!("DELETE FROM atl_follows WHERE user_iid = $1", &[&this_user_iid]);
        
        let rows = db_query!(
            "SELECT iid, rkey FROM atl_posts WHERE author_iid = $1",
            &[&this_user_iid]
        );

        prev_posts = Some(
            rows.into_iter()
                .map(|row| { (row.get(1), row.get(0)) })
                .collect()
        );
    }

    // We don't do a regular iteration here, as we don't really care about the
    // blocks after we're done with them. We take ownership of each block,
    // which makes Rust free them as we're iterating over the `blocks` vector.
    while blocks.len() != 0 {
        let (block_cid, block) = blocks.pop().unwrap();

        let block: Result<Ipld, libipld::error::Error> = DagCborCodec.decode(&block);
        if let Err(err) = block {
            repo_invalid!("could not decode block {block_cid}: {err}");
        }

        let block = block.unwrap();
        let block_type = continue_if_none!(car::get_string(&block, &["$type"])); 
        
        if !mst_lookup.contains_key(&block_cid) {
            // It's expected for repositories returned by the relay to have records
            // that are pending for removal - these are disconnected from the MST, and
            // should be considered "deleted".
            continue;
        }

        match block_type.as_str() {
            "app.bsky.feed.like" | "app.bsky.feed.repost" => {
                let raw_subject = car::get_string(&block, &["subject", "uri"]);
                if raw_subject.is_none() {
                    log_warn!("missing 'subject.uri' field of a like/repost record for {did}");
                    continue;
                }

                let subject = continue_if_none!(
                    atproto::parse_at_uri(raw_subject.unwrap(), atp).await
                );

                if subject.collection != "app.bsky.feed.post" {
                    // Something else than a post was liked (?)
                    continue;
                }

                let post_iid = database::iid_for_post(db, &subject, dbc).await?;
                let author_iid = database::iid_for_account(db, &subject.did, dbc).await?;
                
                let kind = if block_type == "app.bsky.feed.like" {
                    InteractionKind::Like
                } else {
                    InteractionKind::Repost
                };

                let created_at: SystemTime = match car::get_string(&block, &["createdAt"]) {
                    Some(raw) => match DateTime::parse_from_rfc3339(raw) {
                        Ok(date) => date.with_timezone(&chrono::Utc).into(),
                        Err(_) => {
                            log_warn!("a {block_type} record of {did} has an malformed createdAt date");
                            continue;
                        }
                    },
                    None => {
                        log_warn!("a {block_type} record of {did} does not contain a 'createdAt' member");
                        continue;
                    }
                };

                db_exec!(
                    "INSERT INTO atl_interactions VALUES ($1, $2, $3, $4, $5)",
                    &[&post_iid, &this_user_iid, &author_iid, &kind, &created_at]
                );
            }

            "app.bsky.graph.follow" => {
                let subject = car::get_string(&block, &["subject"]);
                if subject.is_none() {
                    log_warn!("a 'app.bsky.graph.follow' record of {did} doesn't have a 'subject' field");
                    continue;
                }

                let followed_iid = database::iid_for_account(db, subject.unwrap(), dbc).await?;
                db_exec!(
                    "INSERT INTO atl_follows VALUES ($1, $2)",
                    &[&this_user_iid, &followed_iid]
                );
            }

            "app.bsky.feed.post" => {
                let rkey = mst_lookup.rkey_from_cid(&block_cid);
                if let Err(err) = rkey {
                    log_warn!("could not get the rkey for a post of {did}: {err}");
                    continue;
                }

                let rkey = rkey.unwrap();
                if !rkey.starts_with("app.bsky.feed.post/") {
                    log_warn!("a record key for a post is invalid ({rkey})");
                    continue;
                }

                // We don't include the "app.bsky.feed.post/" prefix in the database, since
                // it's constant, and as such, redundant.
                let rkey = &rkey[19..];
                
                if repo_seen_before && prev_posts.as_ref().unwrap().contains_key(rkey) {
                    // This post was defined before.
                    prev_posts.as_mut().unwrap().remove(rkey);
                    continue;
                }

                // We call into 'iid_for_post', as the IID for the post might already have
                // been generated (through another reference to the post, for example).
                database::iid_for_post(db, &NormalizedAtUri {
                    did: repo.did.clone(),
                    collection: "app.bsky.feed.post".to_string(),
                    rkey: rkey.to_string()
                }, dbc).await?;
            }

            _ => {
                // We ignore every other record.
                continue;
            }
        }
    }

    // If we have anything left over in the prev_posts dictionary, that means that
    // some posts were removed (we haven't encountered them in this version of the repo).
    if repo_seen_before && prev_posts.as_ref().unwrap().len() != 0 {
        let prev_posts = prev_posts.unwrap();
        let iids: Vec<i32> = prev_posts.into_values().collect();

        db_exec!(
            "DELETE FROM atl_posts WHERE iid = ANY($1)",
            &[&iids]
        );
    }

    let new_head = &repo.head;

    if repo_seen_before {
        db_exec!(
            r#"
            UPDATE atl_meta_repos
            SET head_cid = $1, backfilled_at = CURRENT_TIMESTAMP
            WHERE did = $2
            "#,
            &[&new_head, &short_did]
        );
    } else {
        db_exec!(
            r#"
            INSERT INTO atl_meta_repos (did, head_cid, backfilled_at)
            VALUES ($1, $2, CURRENT_TIMESTAMP)
            "#,
            &[&short_did, &new_head]
        );
    }

    log_info!("updated {did} (head = {new_head})");
    return Ok(());
}
