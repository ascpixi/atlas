use std::collections::hash_map::Entry;
use std::hash::BuildHasher;
use std::sync::Arc;
use std::time::Duration;

use foldhash::{HashMap, HashSet};
use hashbrown::HashTable;
use serde::{Deserialize, Serialize};

use crate::atproto::{AtUri, POST_COLLECTION};
use crate::jetstream::{Event, EventKind, Operation};

pub mod did;
pub mod embeddings;
mod like_window;
pub mod pool;
pub mod rank;
pub mod rerank;
pub mod subscribers;
pub mod tid;
pub mod vector;

use did::{Did, DidRef};
use embeddings::Embeddings;
use like_window::LikeWindow;
use pool::{VectorId, VectorPool};

pub const DIMENSIONS: usize = 64;
pub type Vector = [f32; DIMENSIONS];

/// After this many newer likes, a like only counts half as much.
const HALF_LIFE_LIKES: f32 = 50.0;

/// After how many windows we forget about inactive accounts. This HAS to be more than one, since
/// we keep posts for an entire window, and they refer to accounts by their `ActorId`.
const ACTOR_RETENTION_WINDOWS: u64 = 3;

/// Clients can choose any record key they want, so some posts claim to be from the future.
/// We ignore the ones that are further ahead than this.
const MAX_CLOCK_SKEW_US: u64 = 10 * 60 * 1_000_000;

/// The number of bytes for the recent likes rolling window. A value that's too low means that we don't effectively
/// guard against scripters inflating their likes (see like_window.rs), and a value that's too high means that
/// we use up too much memory.
const LIKE_WINDOW_BYTES: usize = 32 * 1024 * 1024; // 32MiB

/// The number of duplicated likes we allow before like-striking a user (ignoring their likes for 24hrs).
/// There are technically some legit clients out there that can emit two like events without an un-like event,
/// so this is a threshold to only detect the scripters. We don't count the duplicates either way!
const DUPED_LIKES_PER_STRIKE: u8 = 5;

/// After this many like-strikes, the likes of an account stop counting towards posts for `LONG_DISTRUST_US`.
const MAX_STRIKES: u8 = 3;

/// How long the likes of an account stop counting once it has `MAX_STRIKES` strikes, in microseconds.
/// This is also how long we remember a strike.
const LONG_DISTRUST_US: u64 = 30 * 24 * 60 * 60 * 1_000_000;

/// Returns what to multiply all previous likes by when a new one comes in.
pub fn like_decay() -> f32 {
    0.5f32.powf(1.0 / HALF_LIFE_LIKES)
}

/// Represents an account. Do note that these are different each time Atlas is started.
pub type ActorId = u32;

/// Represents how much data the model is holding.
pub struct ModelSize {
    pub accounts: usize,
    pub posts: usize,

    /// How many posts have enough likes to be recommended.
    pub recommendable_posts: usize
}

/// Represents a post, where `tid` is its record key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(packed(4))]
pub struct PostKey {
    pub author: ActorId,
    pub tid: u64
}

struct Actor {
    did: Did,
    embedding_row: Option<u32>,

    /// The sum of the embeddings of all authors this account liked, where newer likes count more.
    /// This is `None` if we don't have an embedding for any of them.
    interests: Option<VectorId>,

    last_active_us: u64
}

impl Actor {
    /// Returns the placeholder for an account we forgot about, whose ID can be reused.
    fn free() -> Actor {
        Actor {
            did: Did::Other("".into()),
            embedding_row: None,
            interests: None,
            last_active_us: 0
        }
    }

    fn is_free(&self) -> bool {
        self.did == Did::Other("".into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reply {
    /// The post isn't a reply, or it's too old for us to know.
    None,

    /// The post is a reply to the given account, or `None` if we can't tell which one.
    To(Option<ActorId>)
}

/// Stores a `Reply` in 4 bytes, using the two highest account IDs to mean "not a reply" and
/// "a reply to an unknown account".
#[derive(Clone, Copy)]
struct PackedReply(u32);

impl PackedReply {
    const NONE: u32 = u32::MAX;
    const TO_UNKNOWN: u32 = u32::MAX - 1;

    fn new(reply: Reply) -> PackedReply {
        match reply {
            Reply::None => PackedReply(Self::NONE),
            Reply::To(None) => PackedReply(Self::TO_UNKNOWN),
            Reply::To(Some(parent)) => PackedReply(parent)
        }
    }

    fn get(self) -> Reply {
        match self.0 {
            Self::NONE => Reply::None,
            Self::TO_UNKNOWN => Reply::To(None),
            parent => Reply::To(Some(parent))
        }
    }
}

#[derive(Clone, Copy)]
enum Likers {
    /// The post only has one like. Most posts never get a second one, so we only store who liked it
    /// instead of a whole vector, which takes up 256 bytes.
    First(ActorId),

    /// The sum of the interests of everyone who liked the post.
    Sum(VectorId)
}

/// Describes a user whose likes aren't counted towards our totals. Users can get a LikeDistrust if they
/// somehow emit a lot of duplicated likes, which suggests intentional inflation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LikeDistrust {
    /// How many strikes the account has.
    pub strikes: u8,

    /// When the account got its latest strike, as a Unix timestamp in microseconds.
    pub last_strike_us: u64,

    /// When its likes count again, as a Unix timestamp in microseconds.
    pub until_us: u64
}

pub struct Post {
    pub likes: u32,
    reply: PackedReply,
    likers: Likers
}

impl Post {
    pub fn reply(&self) -> Reply {
        self.reply.get()
    }
}

pub struct Model {
    embeddings: Arc<Embeddings>,

    /// The interests of accounts and the sums of the interests of everyone who liked a post.
    vectors: VectorPool,

    /// How old a post can be before we forget about it.
    window_us: u64,

    actors: Vec<Actor>,

    /// The ID of each account, found by the hash of its DID.
    actor_ids: HashTable<ActorId>,
    did_hasher: foldhash::fast::RandomState,

    free_actor_ids: Vec<ActorId>,

    posts: HashMap<PostKey, Post>,

    /// Recently deleted posts.
    deleted: HashSet<PostKey>,

    /// The likes we counted most recently.
    recent_likes: LikeWindow,

    /// Users whose likes don't count towards posts, by DID.
    // We COULD make the key a Did but we would have to implement Hash for it and we get strings as input anyways
    // There's not a lot of these, so memory savings would be pretty minimal
    distrusted: HashMap<String, LikeDistrust>,

    /// Who each recent reply is replying to. This is separate from `posts`, since those only
    /// include posts that have been liked at least once.
    replies: HashMap<PostKey, Option<ActorId>>,

    /// The time of the newest event, as a Unix timestamp in microseconds. We use this instead of
    /// the actual time, so that we can also replay old events.
    now_us: u64
}

impl Model {
    pub fn new(embeddings: Arc<Embeddings>, window: Duration, distrusted: HashMap<String, LikeDistrust>) -> Model {
        Model {
            embeddings,
            vectors: VectorPool::default(),
            window_us: window.as_micros() as u64,
            actors: Vec::new(),
            actor_ids: HashTable::new(),
            did_hasher: foldhash::fast::RandomState::default(),
            free_actor_ids: Vec::new(),
            posts: HashMap::default(),
            deleted: HashSet::default(),
            recent_likes: LikeWindow::with_budget(LIKE_WINDOW_BYTES),
            distrusted,
            replies: HashMap::default(),
            now_us: 0
        }
    }

    pub fn now_us(&self) -> u64 {
        self.now_us
    }

    pub fn apply(&mut self, event: &Event) {
        self.now_us = self.now_us.max(event.time_us);

        match (event.kind, event.op) {
            (EventKind::Like, Operation::Create) => {
                if let Some(subject) = &event.subject {
                    self.apply_like(&event.did, &event.rkey, subject, event.time_us);
                }
            }

            (EventKind::Like, Operation::Delete) => self.remove_like(&event.did, &event.rkey),

            (EventKind::Post, Operation::Create | Operation::Update) => self.apply_post(event),
            (EventKind::Post, Operation::Delete) => self.remove_post(&event.did, &event.rkey, event.time_us),
            _ => {}
        }
    }

    fn apply_like(&mut self, liker_did: &str, rkey: &str, subject: &str, time_us: u64) {
        let Some(uri) = AtUri::parse(subject) else {
            return;
        };

        if uri.collection != POST_COLLECTION || !uri.authority.starts_with("did:") {
            return;
        }

        let liker = self.intern(liker_did, time_us);
        let author = self.intern(&uri.authority, time_us);

        if liker == author {
            return; // we don't care about self-likes!
        }

        // First, move the interests of the liker towards the author.
        if let Some(row) = self.actors[author as usize].embedding_row {
            let embedding = self.embeddings.vector(row);
            let vectors = &mut self.vectors;
            let interests = *self.actors[liker as usize].interests.get_or_insert_with(|| vectors.insert(vector::ZERO));
            let interests = vectors.get_mut(interests);

            vector::scale(interests, like_decay());
            vector::add_scaled(interests, embedding, 1.0);
        }

        let Some(tid) = tid::decode(&uri.rkey) else {
            return;
        };

        if !self.is_within_window(tid::timestamp_us(tid)) {
            return;
        }

        // Then, move the post towards the liker.
        let key = PostKey { author, tid };
        if self.deleted.contains(&key) {
            return;
        }

        if self.ignores_likes_of(liker_did, time_us) {
            return;
        }

        let record = self.did_hasher.hash_one((liker_did, rkey));
        let outcome = self.recent_likes.like(liker, key, record);
        if outcome.dupes() == DUPED_LIKES_PER_STRIKE {
            self.distrust(liker_did, time_us);
        }

        if !outcome.counts() {
            return;
        }

        let liker_vector = self.normalized_interests(liker);

        let first_liker = match self.posts.get(&key) {
            Some(Post { likers: Likers::First(first), .. }) => Some(*first),
            _ => None
        };

        let first_liker_vector = first_liker.and_then(|first| self.normalized_interests(first));

        let reply = match self.replies.get(&key) {
            Some(parent) => Reply::To(*parent),
            None => Reply::None
        };

        match self.posts.entry(key) {
            Entry::Vacant(entry) => {
                entry.insert(Post { likes: 1, reply: PackedReply::new(reply), likers: Likers::First(liker) });
            }

            Entry::Occupied(entry) => {
                let post = entry.into_mut();
                post.likes += 1;

                if let Likers::First(_) = post.likers {
                    post.likers = Likers::Sum(self.vectors.insert(first_liker_vector.unwrap_or(vector::ZERO)));
                }

                if let (Likers::Sum(sum), Some(liker_vector)) = (post.likers, liker_vector) {
                    vector::add_scaled(self.vectors.get_mut(sum), &liker_vector, 1.0);
                }
            }
        }
    }

    fn apply_post(&mut self, event: &Event) {
        let Some(tid) = tid::decode(&event.rkey) else {
            return;
        };

        if !self.is_within_window(tid::timestamp_us(tid)) {
            return;
        }

        let author = self.intern(&event.did, event.time_us);
        let key = PostKey { author, tid };

        // This might be an edit, so the post could've been a reply before.
        let Some(parent) = &event.reply_parent else {
            self.replies.remove(&key);

            if let Some(post) = self.posts.get_mut(&key) {
                post.reply = PackedReply::new(Reply::None);
            }

            return;
        };

        let parent_author = AtUri::parse(parent)
            .filter(|uri| uri.authority.starts_with("did:"))
            .map(|uri| self.intern(&uri.authority, event.time_us));

        self.replies.insert(key, parent_author);

        if let Some(post) = self.posts.get_mut(&key) {
            post.reply = PackedReply::new(Reply::To(parent_author));
        }
    }

    /// Registers an un-like.
    fn remove_like(&mut self, liker_did: &str, rkey: &str) {
        let Some(liker) = self.actor_id(liker_did) else {
            return;
        };

        let record = self.did_hasher.hash_one((liker_did, rkey));
        let Some(key) = self.recent_likes.unlike(liker, record) else {
            return;
        };

        // The interests of the liker may have moved a little since the like, so this doesn't take
        // back *exactly* what the like added, but the like window is small so the difference doesn't really matter.
        let liker_vector = self.normalized_interests(liker);

        let Some(post) = self.posts.get_mut(&key) else {
            return;
        };

        if post.likes <= 1 {
            if let Some(post) = self.posts.remove(&key) {
                self.free_likers(post.likers);
            }

            return;
        }

        post.likes -= 1;
        if let (Likers::Sum(sum), Some(liker_vector)) = (post.likers, liker_vector) {
            vector::add_scaled(self.vectors.get_mut(sum), &liker_vector, -1.0);
        }
    }

    fn ignores_likes_of(&self, did: &str, time_us: u64) -> bool {
        self.distrusted.get(did).is_some_and(|distrust| distrust.until_us > time_us)
    }

    /// Gives an account a like-strike for creating too many duplicate likes. See LikeDistrust for more information.
    fn distrust(&mut self, did: &str, time_us: u64) {
        let window_us = self.window_us;
        let distrust = self.distrusted.entry(did.to_string()).or_default();

        if time_us.saturating_sub(distrust.last_strike_us) > LONG_DISTRUST_US {
            distrust.strikes = 0;
        }

        distrust.strikes = distrust.strikes.saturating_add(1);
        distrust.last_strike_us = time_us;

        let duration_us = if distrust.strikes >= MAX_STRIKES { LONG_DISTRUST_US } else { window_us };
        distrust.until_us = time_us + duration_us;

        log::info!(
            "{did} created {DUPED_LIKES_PER_STRIKE} duped likes; ignoring likes for {} hours (strike {}).",
            duration_us / 3_600_000_000,
            distrust.strikes
        );
    }

    /// Returns like-striked users.
    pub fn distrusted(&self) -> &HashMap<String, LikeDistrust> {
        &self.distrusted
    }

    fn remove_post(&mut self, did: &str, rkey: &str, time_us: u64) {
        let Some(tid) = tid::decode(rkey) else {
            return;
        };

        if !self.is_within_window(tid::timestamp_us(tid)) {
            return;
        }

        let key = PostKey { author: self.intern(did, time_us), tid };
        if let Some(post) = self.posts.remove(&key) {
            self.free_likers(post.likers);
        }

        self.replies.remove(&key);
        self.deleted.insert(key);
    }

    fn is_within_window(&self, created_us: u64) -> bool {
        created_us + self.window_us >= self.now_us && created_us <= self.now_us + MAX_CLOCK_SKEW_US
    }

    fn intern(&mut self, did: &str, time_us: u64) -> ActorId {
        if let Some(id) = self.actor_id(did) {
            let actor = &mut self.actors[id as usize];
            actor.last_active_us = actor.last_active_us.max(time_us);
            return id;
        }

        let actor = Actor {
            did: Did::from(did),
            embedding_row: self.embeddings.row(did),
            interests: None,
            last_active_us: time_us
        };

        let id = match self.free_actor_ids.pop() {
            Some(id) => {
                self.actors[id as usize] = actor;
                id
            }

            None => {
                self.actors.push(actor);
                (self.actors.len() - 1) as ActorId
            }
        };

        let actors = &self.actors;
        let hasher = &self.did_hasher;
        let hash = hasher.hash_one(actors[id as usize].did.as_ref());
        self.actor_ids.insert_unique(hash, id, |&id| hasher.hash_one(actors[id as usize].did.as_ref()));
        id
    }

    fn normalized_interests(&self, actor: ActorId) -> Option<Vector> {
        let interests = self.actors[actor as usize].interests?;
        vector::normalized(self.vectors.get(interests))
    }

    fn free_likers(&mut self, likers: Likers) {
        if let Likers::Sum(sum) = likers {
            self.vectors.remove(sum);
        }
    }

    /// Returns the sum of the interests of everyone who liked the post, or `None` if it has only one like.
    pub fn likers_sum(&self, post: &Post) -> Option<&Vector> {
        match post.likers {
            Likers::Sum(sum) => Some(self.vectors.get(sum)),
            Likers::First(_) => None
        }
    }

    /// Forgets old posts and inactive accounts. This function should be invoked every now and then to avoid OOM.
    pub fn sweep(&mut self) {
        let post_cutoff_us = self.now_us.saturating_sub(self.window_us);
        let vectors = &mut self.vectors;
        self.posts.retain(|key, post| {
            let is_recent = tid::timestamp_us(key.tid) >= post_cutoff_us;
            if !is_recent {
                if let Likers::Sum(sum) = post.likers {
                    vectors.remove(sum);
                }
            }

            is_recent
        });

        self.replies.retain(|key, _| tid::timestamp_us(key.tid) >= post_cutoff_us);
        self.deleted.retain(|key| tid::timestamp_us(key.tid) >= post_cutoff_us);

        let now_us = self.now_us;
        self.distrusted.retain(|_, distrust| {
            distrust.until_us > now_us || now_us.saturating_sub(distrust.last_strike_us) <= LONG_DISTRUST_US
        });

        let actor_cutoff_us = self.now_us.saturating_sub(self.window_us * ACTOR_RETENTION_WINDOWS);
        for (id, actor) in self.actors.iter_mut().enumerate() {
            if actor.is_free() || actor.last_active_us >= actor_cutoff_us {
                continue;
            }

            let hash = self.did_hasher.hash_one(actor.did.as_ref());
            if let Ok(entry) = self.actor_ids.find_entry(hash, |&other| other == id as ActorId) {
                entry.remove();
            }

            if let Some(interests) = actor.interests {
                self.vectors.remove(interests);
            }

            *actor = Actor::free();
            self.free_actor_ids.push(id as ActorId);
        }
    }

    pub fn size(&self) -> ModelSize {
        ModelSize {
            accounts: self.actor_ids.len(),
            posts: self.posts.len(),
            recommendable_posts: self.posts.values().filter(|post| matches!(post.likers, Likers::Sum(_))).count()
        }
    }

    pub fn posts(&self) -> impl Iterator<Item = (&PostKey, &Post)> {
        self.posts.iter()
    }

    pub fn post(&self, key: PostKey) -> Option<&Post> {
        self.posts.get(&key)
    }

    pub fn actor_id(&self, did: &str) -> Option<ActorId> {
        let did = DidRef::parse(did);
        let hash = self.did_hasher.hash_one(did);
        self.actor_ids.find(hash, |&id| self.actors[id as usize].did.as_ref() == did).copied()
    }

    pub fn did_of(&self, actor: ActorId) -> &Did {
        &self.actors[actor as usize].did
    }

    pub fn post_uri(&self, key: PostKey) -> String {
        format!("at://{}/{POST_COLLECTION}/{}", self.did_of(key.author), tid::encode(key.tid))
    }

    /// Returns the key of the post with the given AT URI, or `None` if we don't know its author.
    pub fn post_key(&self, uri: &str) -> Option<PostKey> {
        let uri = AtUri::parse(uri)?;
        if uri.collection != POST_COLLECTION {
            return None;
        }

        Some(PostKey {
            author: self.actor_id(&uri.authority)?,
            tid: tid::decode(&uri.rkey)?
        })
    }

    /// Returns the normalized vector of a post. This is based on who liked it, or on its author if
    /// it doesn't have enough likes yet.
    pub fn post_vector(&self, key: PostKey) -> Option<Vector> {
        let likers = self.posts.get(&key).and_then(|post| self.likers_sum(post)).and_then(vector::normalized);

        likers.or_else(|| {
            let row = self.actors[key.author as usize].embedding_row?;
            Some(*self.embeddings.vector(row))
        })
    }
}
