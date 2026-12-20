use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use super::embeddings::Embeddings;
use super::rank::Viewer;
use super::{like_decay, vector, Model, Vector};

/// How much a subscriber has to like an author for them to be in-network. If they only liked them
/// once, it takes about 200 newer likes to drop below this.
const IN_NETWORK_MIN_WEIGHT: f32 = 0.05;

/// How many likes a "show more like this" is worth.
const MORE_WEIGHT: f32 = 2.0;

/// How many "show less like this" posts we remember (this follows an LRU eviction policy).
const MAX_LESS: usize = 32;

/// How many liked posts to compare other posts to.
const MAX_RECENT_LIKES: usize = 300;

/// How long to mute an author for after a "show less like this" on one of their posts.
const LESS_MUTE_US: u64 = 3 * 24 * 3_600_000_000;

/// How long we remember seen and liked posts for. This has to be longer than the window of the model,
/// or we could recommend the same post twice.
const REMEMBER_POSTS_US: u64 = 48 * 3_600_000_000;

/// Represents something a subscriber did with a post in the feed. Clients report these through
/// `app.bsky.feed.sendInteractions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interaction {
    RequestMore,
    RequestLess,
    Seen,
    Like,
    Repost,
    Reply,
    Quote,

    // these are only sent by bluesky to their own official feeds (e.g. Discover), unfortunately
    ClickthroughItem,
    ClickthroughAuthor,
    ClickthroughReposter,
    ClickthroughEmbed,
    Share
}

impl Interaction {
    /// Parses the name of an interaction, e.g. `app.bsky.feed.defs#requestLess`.
    pub fn parse(token: &str) -> Option<Interaction> {
        let name = token.strip_prefix("app.bsky.feed.defs#")?;

        Some(match name {
            "requestMore" => Interaction::RequestMore,
            "requestLess" => Interaction::RequestLess,
            "clickthroughItem" => Interaction::ClickthroughItem,
            "clickthroughAuthor" => Interaction::ClickthroughAuthor,
            "clickthroughReposter" => Interaction::ClickthroughReposter,
            "clickthroughEmbed" => Interaction::ClickthroughEmbed,
            "interactionSeen" => Interaction::Seen,
            "interactionLike" => Interaction::Like,
            "interactionRepost" => Interaction::Repost,
            "interactionReply" => Interaction::Reply,
            "interactionQuote" => Interaction::Quote,
            "interactionShare" => Interaction::Share,
            _ => return None
        })
    }
}

/// Represents a person who uses the feed. We save these to disk, so accounts are stored as DIDs
/// instead of `ActorId`s, which change every time Atlas is started.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Subscriber {
    /// The sum of the embeddings of all authors they liked, where newer likes count more. Also includes
    /// what they did in the feed.
    #[serde(default)]
    interests: Vec<f32>,

    /// How much they like each author.
    #[serde(default)]
    authors: HashMap<String, f32>,

    /// The AT URIs of recently liked posts, along with when they were liked.
    #[serde(default)]
    liked: HashMap<String, u64>,

    /// The AT URIs of the last posts they liked, oldest first. Unlike `liked`, these can be of any age.
    #[serde(default)]
    pub recent_likes: VecDeque<String>,

    /// The AT URIs of recently seen posts, along with when they were seen.
    #[serde(default)]
    seen: HashMap<String, u64>,

    /// The vectors of posts they asked to see less of, oldest first.
    #[serde(default)]
    less: VecDeque<Vec<f32>>,

    /// The authors we shouldn't recommend, along with when to unmute them.
    #[serde(default)]
    muted: HashMap<String, u64>,

    #[serde(default)]
    pub last_request_us: u64
}

/// Represents a like from the repository of a subscriber.
pub struct ImportedLike {
    pub post: String,
    pub author: String,
    pub time_us: u64
}

impl Subscriber {
    /// Creates a subscriber from their previous likes. This has the same result as calling `record_like`
    /// for each one, from the oldest to the newest.
    pub fn from_likes(mut likes: Vec<ImportedLike>, embeddings: &Embeddings, now_us: u64) -> Subscriber {
        likes.sort_by_key(|like| std::cmp::Reverse(like.time_us));

        let mut subscriber = Subscriber::default();
        let mut interests = vector::ZERO;
        let decay = like_decay();
        let mut weight = 1.0;

        for like in &likes {
            if let Some(embedding) = embeddings.of(&like.author) {
                vector::add_scaled(&mut interests, embedding, weight);
            }

            *subscriber.authors.entry(like.author.clone()).or_default() += weight;

            if like.time_us + REMEMBER_POSTS_US >= now_us {
                subscriber.liked.insert(like.post.clone(), like.time_us);
            }

            weight *= decay;
        }

        subscriber.authors.retain(|_, weight| *weight >= IN_NETWORK_MIN_WEIGHT);
        subscriber.set_interests(interests);
        subscriber.recent_likes = likes
            .iter()
            .take(MAX_RECENT_LIKES)
            .rev()
            .map(|like| like.post.clone())
            .collect();

        subscriber
    }

    fn interests(&self) -> Vector {
        vector::from_slice(&self.interests).unwrap_or(vector::ZERO)
    }

    fn set_interests(&mut self, interests: Vector) {
        self.interests = interests.to_vec();
    }

    fn add_interest(&mut self, direction: &Vector, weight: f32) {
        let mut interests = self.interests();
        vector::add_scaled(&mut interests, direction, weight);
        self.set_interests(interests);
    }

    fn add_recent_like(&mut self, post: &str) {
        self.recent_likes.push_back(post.to_string());

        if self.recent_likes.len() > MAX_RECENT_LIKES {
            self.recent_likes.pop_front();
        }
    }

    pub fn record_like(&mut self, post: &str, author: &str, embedding: Option<&Vector>, time_us: u64) {
        if self.liked.contains_key(post) {
            return;
        }

        let decay = like_decay();

        for weight in self.authors.values_mut() {
            *weight *= decay;
        }

        self.authors.retain(|_, weight| *weight >= IN_NETWORK_MIN_WEIGHT);
        *self.authors.entry(author.to_string()).or_default() += 1.0;

        let mut interests = self.interests();
        vector::scale(&mut interests, decay);

        if let Some(embedding) = embedding {
            vector::add_scaled(&mut interests, embedding, 1.0);
        }

        self.set_interests(interests);
        self.liked.insert(post.to_string(), time_us);
        self.add_recent_like(post);
    }

    /// Updates what we know about the subscriber after they interact with a post. `post_vector` should
    /// come from `Model::post_vector`.
    pub fn record_interaction(
        &mut self,
        interaction: Interaction,
        post: &str,
        author: &str,
        post_vector: Option<&Vector>,
        time_us: u64
    ) {
        match interaction {
            Interaction::Seen => {
                self.seen.insert(post.to_string(), time_us);
            }

            Interaction::RequestMore => {
                self.muted.remove(author);
                *self.authors.entry(author.to_string()).or_default() += MORE_WEIGHT;
                self.add_recent_like(post);

                if let Some(post_vector) = post_vector {
                    self.add_interest(post_vector, MORE_WEIGHT);
                }
            }

            Interaction::RequestLess => {
                self.authors.remove(author);
                self.muted.insert(author.to_string(), time_us + LESS_MUTE_US);
                self.seen.insert(post.to_string(), time_us);

                if let Some(post_vector) = post_vector {
                    self.less.push_back(post_vector.to_vec());

                    if self.less.len() > MAX_LESS {
                        self.less.pop_front();
                    }
                }
            }

            // We already get likes from Jetstream, and we don't really care about all of the other interaction types.
            Interaction::ClickthroughItem
            | Interaction::ClickthroughAuthor
            | Interaction::ClickthroughReposter
            | Interaction::ClickthroughEmbed
            | Interaction::Like
            | Interaction::Repost
            | Interaction::Reply
            | Interaction::Quote
            | Interaction::Share => {}
        }
    }

    /// Forgets old posts and mutes.
    pub fn expire(&mut self, now_us: u64) {
        let cutoff_us = now_us.saturating_sub(REMEMBER_POSTS_US);
        self.liked.retain(|_, time_us| *time_us >= cutoff_us);
        self.seen.retain(|_, time_us| *time_us >= cutoff_us);
        self.muted.retain(|_, until_us| *until_us > now_us);
    }

    /// Converts the subscriber to a `Viewer`, which is what `rank` expects.
    pub fn viewer(&self, model: &Model, now_us: u64) -> Viewer {
        let authors = self.authors
            .iter()
            .filter(|(_, weight)| **weight >= IN_NETWORK_MIN_WEIGHT)
            .filter_map(|(did, weight)| Some((model.actor_id(did)?, *weight)))
            .collect();

        let muted = self.muted
            .iter()
            .filter(|(_, until_us)| **until_us > now_us)
            .filter_map(|(did, _)| model.actor_id(did))
            .collect();

        let excluded: HashSet<_> = self.liked
            .keys()
            .chain(self.seen.keys())
            .filter_map(|uri| model.post_key(uri))
            .collect();

        Viewer {
            interests: vector::normalized(&self.interests()),
            authors,
            muted,
            excluded,
            less: self.less.iter().filter_map(|values| vector::from_slice(values)).collect()
        }
    }
}
