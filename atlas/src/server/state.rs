use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::{Mutex, RwLock};
use tokio::sync::{watch, Notify};

use crate::atproto::{AtUri, AtprotoClient};
use crate::content::image::ImageModel;
use crate::content::text::TextModel;
use crate::content::ContentStore;
use crate::feedback::FeedbackLog;
use crate::jetstream::{Event, EventKind, Operation};
use crate::model::embeddings::Embeddings;
use crate::model::rank::{self, Pick, RankOptions, Source};
use crate::model::rerank::{rerank, Candidate};
use crate::model::subscribers::{ImportedLike, Interaction, Subscriber};
use crate::model::Model;
use crate::util;

use super::auth::Verifier;
use super::FEED_LENGTH;

/// How long someone can scroll through the same feed for.
const SESSION_DURATION: Duration = Duration::from_secs(30 * 60);

/// Everyone who is logged out gets the same feed. This is how often we update it.
const LOGGED_OUT_FEED_DURATION: Duration = Duration::from_secs(5 * 60);

/// How many previous likes to import when someone uses the feed for the first time.
const MAX_IMPORTED_LIKES: usize = 500;

/// How long someone has to wait for their likes to be imported. If it takes longer, they get a feed
/// with popular posts instead.
const MAX_IMPORT_WAIT: Duration = Duration::from_secs(3);

/// How long to remember someone who doesn't use the feed anymore.
const REMEMBER_SUBSCRIBERS_US: u64 = 30 * 24 * 3_600_000_000;

/// Represents a feed that someone is scrolling through.
pub struct Session {
    pub id: String,
    pub items: Vec<FeedItem>,
    created_at: Instant
}

pub struct FeedItem {
    pub post: String,
    pub source: Source,
    pub score: f32
}

/// Represents everything the server needs to handle a request. When locking both `subscribers` and
/// `imports`, `subscribers` HAS to be locked first.
pub struct AppState {
    pub model: RwLock<Model>,
    pub embeddings: Arc<Embeddings>,
    pub text_model: TextModel,
    pub image_model: ImageModel,
    pub content: RwLock<ContentStore>,

    /// All subscribers, by their DID.
    pub subscribers: Mutex<HashMap<String, Subscriber>>,

    /// The subscribers whose likes are still being imported, by their DID. The value changes to `true`
    /// when we're done.
    pub imports: Mutex<HashMap<String, watch::Receiver<bool>>>,

    /// Wakes up the reader when there's a new subscriber.
    pub subscriber_added: Notify,

    /// The current session of each viewer, by their DID. Everyone who is logged out shares the one
    /// under `None`.
    pub sessions: Mutex<HashMap<Option<String>, Arc<Session>>>,

    pub feedback: FeedbackLog,
    pub client: AtprotoClient,
    pub verifier: Verifier,
    pub feed_uri: String,
    pub hostname: String,
    pub dev: bool,
    pub rank: RankOptions,
    pub subscribers_path: PathBuf,
    pub content_path: PathBuf,
    pub distrusted_path: PathBuf
}

impl AppState {
    pub fn apply_event(&self, event: &Event) {
        self.model.write().apply(event);

        if event.kind != EventKind::Like || event.op != Operation::Create {
            return;
        }

        let mut subscribers = self.subscribers.lock();
        let Some(subscriber) = subscribers.get_mut(&event.did) else {
            return;
        };

        if let Some(post) = event.subject.as_deref().and_then(AtUri::parse) {
            let embedding = self.embeddings.of(&post.authority);
            subscriber.record_like(&post.to_string(), &post.authority, embedding, event.time_us);
        }
    }

    /// Forgets old data and saves the rest.
    pub fn maintain(&self) {
        let size = {
            let mut model = self.model.write();
            model.sweep();
            model.size()
        };

        let now_us = util::now_us();
        self.subscribers.lock().retain(|_, subscriber| {
            subscriber.expire(now_us);
            subscriber.last_request_us + REMEMBER_SUBSCRIBERS_US >= now_us
        });

        let read_posts = {
            let mut content = self.content.write();
            content.sweep(now_us);
            content.len()
        };

        self.sessions.lock().retain(|_, session| session.created_at.elapsed() < SESSION_DURATION);

        if let Err(err) = self.save_subscribers() {
            log::error!("Could not save the subscribers: {err:#}");
        }

        if let Err(err) = self.save_content() {
            log::error!("Could not save the content of posts: {err:#}");
        }

        if let Err(err) = self.save_distrusted() {
            log::error!("Could not save the distrusted accounts: {err:#}");
        }

        log::info!(
            "The model has {} accounts and {} posts, {} of which can be recommended. We know the content of {read_posts} posts.",
            size.accounts,
            size.posts,
            size.recommendable_posts
        );
    }

    pub fn save_subscribers(&self) -> anyhow::Result<()> {
        let json = serde_json::to_vec(&*self.subscribers.lock())?;
        util::save_compressed(&self.subscribers_path, &json)
    }

    pub fn save_distrusted(&self) -> anyhow::Result<()> {
        let json = serde_json::to_vec(self.model.read().distrusted())?;
        util::save_compressed(&self.distrusted_path, &json)
    }

    pub fn save_content(&self) -> anyhow::Result<()> {
        let json = serde_json::to_vec(&*self.content.read())?;
        util::save_compressed(&self.content_path, &json)
    }

    /// Creates a subscriber for `did` if there isn't one already. If importing their likes takes too
    /// long, this returns early, and the import continues in the background.
    pub async fn ensure_subscriber(self: &Arc<Self>, did: &str) {
        let mut import = {
            let mut subscribers = self.subscribers.lock();
            if let Some(subscriber) = subscribers.get_mut(did) {
                subscriber.last_request_us = util::now_us();
                return;
            }

            self.imports
                .lock()
                .entry(did.to_string())
                .or_insert_with(|| self.start_import(did.to_string()))
                .clone()
        };

        if tokio::time::timeout(MAX_IMPORT_WAIT, import.wait_for(|done| *done)).await.is_err() {
            log::info!("The likes of {did} are still being imported, so they'll get popular posts for now.");
        }
    }

    fn start_import(self: &Arc<Self>, did: String) -> watch::Receiver<bool> {
        let (sender, receiver) = watch::channel(false);
        let state = self.clone();

        tokio::spawn(async move {
            state.import_subscriber(&did).await;
            let _ = sender.send(true);
        });

        receiver
    }

    async fn import_subscriber(&self, did: &str) {
        let likes = self.client.list_recent_likes(did, MAX_IMPORTED_LIKES).await.unwrap_or_else(|err| {
            log::warn!("Could not import the likes of {did}, so they'll start without any: {err:#}");
            Vec::new()
        });

        log::info!("Imported {} likes of {did}.", likes.len());

        // Clients can choose any date they want, so we don't trust them
        let now_us = util::now_us();
        let likes = likes
            .into_iter()
            .map(|like| ImportedLike {
                post: like.post.to_string(),
                author: like.post.authority,
                time_us: like.created_at.timestamp_micros().clamp(0, now_us as i64) as u64
            })
            .collect();

        let mut subscriber = Subscriber::from_likes(likes, &self.embeddings, now_us);
        subscriber.last_request_us = now_us;

        let mut subscribers = self.subscribers.lock();
        subscribers.insert(did.to_string(), subscriber);
        self.imports.lock().remove(did);
        self.subscriber_added.notify_one();
    }

    /// Returns the feed that the viewer is currently scrolling through, if there is one.
    pub fn current_session(&self, viewer: Option<&str>) -> Option<Arc<Session>> {
        self.sessions
            .lock()
            .get(&viewer.map(str::to_string))
            .filter(|session| session.created_at.elapsed() < SESSION_DURATION)
            .cloned()
    }

    pub async fn create_session(self: &Arc<Self>, viewer: Option<&str>) -> anyhow::Result<Arc<Session>> {
        let state = self.clone();
        let viewer = viewer.map(str::to_string);

        // Ranking goes through every recent post, so we can't do this on a thread that handles requests.
        let session = tokio::task::spawn_blocking(move || {
            let session = Arc::new(Session {
                id: util::random_id(),
                items: state.rank(viewer.as_deref()),
                created_at: Instant::now()
            });

            state.sessions.lock().insert(viewer, session.clone());
            session
        }).await?;

        Ok(session)
    }

    fn rank(&self, viewer: Option<&str>) -> Vec<FeedItem> {
        let started_at = Instant::now();
        let subscriber = viewer.and_then(|did| self.subscribers.lock().get(did).cloned());

        let model = self.model.read();
        let rank_viewer = subscriber
            .as_ref()
            .map(|subscriber| subscriber.viewer(&model, model.now_us()))
            .unwrap_or_default();

        let mut picks = rank::rank(&model, &rank_viewer, &self.rank);
        if let Some(subscriber) = &subscriber {
            picks = self.rerank(&model, picks, subscriber);
        }

        let items: Vec<_> = picks
            .into_iter()
            .map(|pick| FeedItem {
                post: model.post_uri(pick.post),
                source: pick.source,
                score: pick.score
            })
            .collect();

        log::info!(
            "Ranked {} posts for {} in {:?}.",
            items.len(),
            viewer.unwrap_or("a logged out viewer"),
            started_at.elapsed()
        );

        items
    }

    fn rerank(&self, model: &Model, picks: Vec<Pick>, subscriber: &Subscriber) -> Vec<Pick> {
        let posts: Vec<_> = picks.iter().map(|pick| model.post_uri(pick.post)).collect();
        let content = self.content.read();
        let similarities = content.similarities_to_likes(&posts, &subscriber.recent_likes);
        let less_similarities = content.similarities(&posts, &subscriber.recent_less);

        let candidates = picks
            .into_iter()
            .zip(&posts)
            .zip(similarities)
            .zip(less_similarities)
            .map(|(((pick, post), similarity), less_similarities)| Candidate {
                pick,
                similarity,
                less_similarities,
                likes: model.post(pick.post).map_or(0, |post| post.likes),
                contention: content.contention(post)
            })
            .collect();

        rerank(candidates)
    }

    pub fn record_interaction(&self, viewer: &str, interaction: Interaction, post: &str, time_us: u64) {
        let Some(author) = AtUri::parse(post).map(|uri| uri.authority) else {
            return;
        };

        let post_vector = {
            let model = self.model.read();
            model.post_key(post).and_then(|key| model.post_vector(key))
        };

        let mut subscribers = self.subscribers.lock();
        let Some(subscriber) = subscribers.get_mut(viewer) else {
            return;
        };

        if self.dev && interaction == Interaction::Like {
            subscriber.record_like(post, &author, self.embeddings.of(&author), time_us);
            return;
        }

        subscriber.record_interaction(interaction, post, &author, post_vector.as_ref(), time_us);
    }
}

impl Session {
    /// Returns `true` if the feed is new enough to be shown to someone else who is logged out.
    pub fn is_fresh(&self) -> bool {
        // If we don't have enough posts for a full feed, we've probably just started.
        self.items.len() == FEED_LENGTH && self.created_at.elapsed() < LOGGED_OUT_FEED_DURATION
    }
}
