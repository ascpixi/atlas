use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Public Jetstream instances operated by Bluesky.
pub const PUBLIC_INSTANCES: &[&str] = &[
    "wss://jetstream2.us-east.bsky.network",
    "wss://jetstream1.us-east.bsky.network",
    "wss://jetstream2.us-west.bsky.network",
    "wss://jetstream1.us-west.bsky.network"
];

/// The record collections we subscribe to.
pub const WANTED_COLLECTIONS: &[&str] = &[
    "app.bsky.feed.post",
    "app.bsky.feed.like",
    "app.bsky.feed.repost",
    "app.bsky.graph.follow",
    "app.bsky.graph.block"
];

/// Builds the subscription URL for a Jetstream instance.
pub fn subscribe_url(instance: &str, cursor: Option<u64>) -> String {
    let mut url = format!("{instance}/subscribe?");

    for collection in WANTED_COLLECTIONS {
        url.push_str(&format!("wantedCollections={collection}&"));
    }

    if let Some(cursor) = cursor {
        url.push_str(&format!("cursor={cursor}&"));
    }

    url.pop();
    url
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventKind {
    Post,
    Like,
    Repost,
    Follow,
    Block
}

impl EventKind {
    pub const ALL: [EventKind; 5] = [
        EventKind::Post,
        EventKind::Like,
        EventKind::Repost,
        EventKind::Follow,
        EventKind::Block
    ];

    fn from_collection(collection: &str) -> Option<EventKind> {
        match collection {
            "app.bsky.feed.post" => Some(EventKind::Post),
            "app.bsky.feed.like" => Some(EventKind::Like),
            "app.bsky.feed.repost" => Some(EventKind::Repost),
            "app.bsky.graph.follow" => Some(EventKind::Follow),
            "app.bsky.graph.block" => Some(EventKind::Block),
            _ => None
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            EventKind::Post => "posts",
            EventKind::Like => "likes",
            EventKind::Repost => "reposts",
            EventKind::Follow => "follows",
            EventKind::Block => "blocks"
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Operation {
    Create,

    /// The record was replaced with a new version. This is how post edits work - do note that
    /// we get the entire post again, not just what changed.
    Update,

    Delete
}

/// Media that may be attached to a post.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Media {
    Images,
    Video,
    External
}

/// Represents a single record creation, update or deletion.
/// This struct only carries the data Atlas needs, and does not represent ALL data Bluesky hands us.
#[derive(Debug, Serialize, Deserialize)]
pub struct Event {
    /// When Jetstream received the event, as a Unix timestamp in microseconds.
    pub time_us: u64,

    /// The DID of the account that created, updated or deleted the record.
    pub did: String,

    pub kind: EventKind,
    pub op: Operation,
    pub rkey: String,

    /// For likes and reposts, the AT URI of the post. For follows and blocks, the DID of
    /// the account. Do note that deletions do not set this, and have to be matched to their
    /// creation through `did` and `rkey`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub langs: Option<Vec<String>>,

    /// The AT URI of the post this post replies to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_parent: Option<String>,

    /// The AT URI of the root post of the thread this post replies in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_root: Option<String>,

    /// The AT URI of the post this post quotes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media: Option<Media>
}

#[derive(Deserialize)]
struct RawEvent<'a> {
    did: String,
    time_us: u64,
    kind: &'a str,

    #[serde(borrow)]
    commit: Option<RawCommit<'a>>
}

#[derive(Deserialize)]
struct RawCommit<'a> {
    operation: &'a str,
    collection: &'a str,
    rkey: String,

    #[serde(borrow)]
    record: Option<&'a RawValue>
}

#[derive(Deserialize)]
struct StrongRef {
    uri: String
}

#[derive(Deserialize)]
struct SubjectRefRecord {
    subject: StrongRef
}

#[derive(Deserialize)]
struct SubjectDidRecord {
    subject: String
}

#[derive(Deserialize)]
struct ReplyRef {
    parent: StrongRef,
    root: StrongRef
}

#[derive(Deserialize)]
struct PostRecord {
    #[serde(default)]
    text: String,

    #[serde(default)]
    langs: Option<Vec<String>>,

    #[serde(default)]
    reply: Option<ReplyRef>,

    #[serde(default)]
    embed: Option<serde_json::Value>
}

/// Represents the reason why a Jetstream message didn't turn into an `Event`.
#[derive(Debug)]
pub enum Skipped {
    /// The message is valid, but it's not something we track (e.g. an identity change)
    Irrelevant,

    /// The message or its record doesn't match the schema we expect.
    Malformed
}

/// Parses a single Jetstream message.
pub fn parse_message(message: &str, include_text: bool) -> Result<Event, Skipped> {
    let raw: RawEvent = serde_json::from_str(message).map_err(|_| Skipped::Malformed)?;

    // Jetstream also sends "identity" and "account" events, which we don't need.
    if raw.kind != "commit" {
        return Err(Skipped::Irrelevant);
    }

    let commit = raw.commit.ok_or(Skipped::Malformed)?;
    let kind = EventKind::from_collection(commit.collection).ok_or(Skipped::Irrelevant)?;

    let op = match commit.operation {
        "create" => Operation::Create,
        "update" => Operation::Update,
        "delete" => Operation::Delete,
        _ => return Err(Skipped::Malformed)
    };

    let mut event = Event {
        time_us: raw.time_us,
        did: raw.did,
        kind,
        op,
        rkey: commit.rkey,
        subject: None,
        text: None,
        langs: None,
        reply_parent: None,
        reply_root: None,
        quote: None,
        media: None
    };

    if op == Operation::Delete {
        return Ok(event);
    }

    let record = commit.record.ok_or(Skipped::Malformed)?.get();

    match kind {
        EventKind::Like | EventKind::Repost => {
            let record: SubjectRefRecord = parse_record(record)?;
            event.subject = Some(record.subject.uri);
        }

        EventKind::Follow | EventKind::Block => {
            let record: SubjectDidRecord = parse_record(record)?;
            event.subject = Some(record.subject);
        }

        EventKind::Post => {
            let record: PostRecord = parse_record(record)?;

            if include_text {
                event.text = Some(record.text);
            }

            if let Some(reply) = record.reply {
                event.reply_parent = Some(reply.parent.uri);
                event.reply_root = Some(reply.root.uri);
            }

            if let Some(embed) = &record.embed {
                (event.quote, event.media) = read_embed(embed);
            }

            event.langs = record.langs;
        }
    }

    Ok(event)
}

fn parse_record<'a, T: Deserialize<'a>>(record: &'a str) -> Result<T, Skipped> {
    serde_json::from_str(record).map_err(|_| Skipped::Malformed)
}

/// Returns the quoted post (if any) and the kind of media (if any) of a post embed.
fn read_embed(embed: &serde_json::Value) -> (Option<String>, Option<Media>) {
    let embed_type = embed["$type"].as_str().unwrap_or_default();

    let media_of = |media_type: &str| match media_type {
        "app.bsky.embed.images" => Some(Media::Images),
        "app.bsky.embed.video" => Some(Media::Video),
        "app.bsky.embed.external" => Some(Media::External),
        _ => None
    };

    // Record embeds can also point at feed generators, lists or starter packs.
    let quoted_post_at = |pointer: &str| embed.pointer(pointer)
        .and_then(|uri| uri.as_str())
        .filter(|uri| uri.contains("/app.bsky.feed.post/"))
        .map(str::to_string);

    match embed_type {
        "app.bsky.embed.record" => (quoted_post_at("/record/uri"), None),

        // A quote with media attached has the quoted post one level deeper, as
        // `record.record`, and the media under `media`.
        "app.bsky.embed.recordWithMedia" => {
            let media_type = embed.pointer("/media/$type")
                .and_then(|media_type| media_type.as_str())
                .unwrap_or_default();

            (quoted_post_at("/record/record/uri"), media_of(media_type))
        }

        other => (None, media_of(other))
    }
}
