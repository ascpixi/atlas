use std::collections::HashMap;

use anyhow::{anyhow, bail};
use chrono::{DateTime, Utc};
use libipld::{cbor::DagCborCodec, codec::Codec, Cid, Ipld};

use super::{ipld, mst::MstLookup, AtUri, Car};

// https://atproto.com/specs/repository#repo-data-structure-v3
const SUPPORTED_REPO_VERSION: i64 = 3;

/// Represents a like or a repost of a post.
pub struct Interaction {
    pub subject: AtUri,
    pub created_at: DateTime<Utc>
}

/// Represents a post made by the owner of the repository.
pub struct Post {
    pub rkey: String,
    pub created_at: DateTime<Utc>,

    /// The post this post replies to.
    pub reply_parent: Option<AtUri>
}

/// All of the records of a repository that we care about.
#[derive(Default)]
pub struct RepoRecords {
    pub likes: Vec<Interaction>,
    pub reposts: Vec<Interaction>,
    pub posts: Vec<Post>,

    /// The DIDs of the accounts the owner follows.
    pub follows: Vec<String>,

    /// The DIDs of the accounts the owner blocks.
    pub blocks: Vec<String>,

    /// The number of records we had to skip because they were malformed.
    pub malformed: usize
}

/// Reads the records of a repository, as returned by `com.atproto.sync.getRepo`.
//
// /!\ NOTE: Repository schema/data should not be trusted, and should always be
//           validated beforehand.
pub fn read_records(car: Car) -> anyhow::Result<RepoRecords> {
    let (blocks, header) = car;

    let [root_cid] = header.roots.as_slice() else {
        bail!("The repository has {} roots, while we expected exactly one.", header.roots.len());
    };

    let block_map: HashMap<&Cid, &Vec<u8>> = blocks
        .iter()
        .map(|(cid, block)| (cid, block))
        .collect();

    let commit = block_map
        .get(root_cid)
        .ok_or_else(|| anyhow!("The repository does not contain its signed commit block."))?;

    let commit: Ipld = DagCborCodec.decode(commit)?;

    let version = ipld::get_int(&commit, &["version"]);
    if version != Some(SUPPORTED_REPO_VERSION) {
        bail!("The repository has an unsupported version ({version:?}).");
    }

    let mst_root = ipld::get_cid_link(&commit, &["data"])
        .ok_or_else(|| anyhow!("The repository commit does not point to an MST root."))?;

    let mst = MstLookup::new(*mst_root, &block_map).map_err(|err| anyhow!(err))?;

    let mut records = RepoRecords::default();

    for (cid, block) in &blocks {
        // It's expected for repositories returned by the relay to have records
        // that are pending for removal - these are disconnected from the MST, and
        // should be considered "deleted".
        if !mst.contains_key(cid) {
            continue;
        }

        let Ok(record) = DagCborCodec.decode::<Ipld>(block) else {
            records.malformed += 1;
            continue;
        };

        let Some(record_type) = ipld::get_string(&record, &["$type"]) else {
            continue;
        };

        let was_read = match record_type.as_str() {
            "app.bsky.feed.like" => read_interaction(&record).map(|like| push_if_post(&mut records.likes, like)),
            "app.bsky.feed.repost" => read_interaction(&record).map(|repost| push_if_post(&mut records.reposts, repost)),
            "app.bsky.feed.post" => read_post(&record, cid, &mst).map(|post| records.posts.push(post)),
            "app.bsky.graph.follow" => read_subject_did(&record).map(|did| records.follows.push(did)),
            "app.bsky.graph.block" => read_subject_did(&record).map(|did| records.blocks.push(did)),
            _ => continue
        };

        if was_read.is_none() {
            records.malformed += 1;
        }
    }

    Ok(records)
}

fn read_created_at(record: &Ipld) -> Option<DateTime<Utc>> {
    let raw = ipld::get_string(record, &["createdAt"])?;
    let parsed = DateTime::parse_from_rfc3339(raw).ok()?;
    Some(parsed.with_timezone(&Utc))
}

fn read_interaction(record: &Ipld) -> Option<Interaction> {
    let subject = AtUri::parse(ipld::get_string(record, &["subject", "uri"])?)?;

    Some(Interaction {
        subject,
        created_at: read_created_at(record)?
    })
}

/// Adds `interaction` to `target`, but only if it points to a post - you can also like feeds, for example.
fn push_if_post(target: &mut Vec<Interaction>, interaction: Interaction) {
    if interaction.subject.collection == super::POST_COLLECTION {
        target.push(interaction);
    }
}

fn read_post(record: &Ipld, cid: &Cid, mst: &MstLookup) -> Option<Post> {
    // MST keys have the form of "<collection>/<rkey>".
    let key = mst.rkey_from_cid(cid).ok()?;
    let rkey = key.strip_prefix("app.bsky.feed.post/")?;

    let reply_parent = ipld::get_string(record, &["reply", "parent", "uri"])
        .and_then(|uri| AtUri::parse(uri));

    Some(Post {
        rkey: rkey.to_string(),
        created_at: read_created_at(record)?,
        reply_parent
    })
}

fn read_subject_did(record: &Ipld) -> Option<String> {
    let subject = ipld::get_string(record, &["subject"])?;

    if !subject.starts_with("did:") {
        return None;
    }

    Some(subject.clone())
}
