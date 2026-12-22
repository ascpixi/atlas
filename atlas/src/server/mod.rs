use std::collections::HashMap;
use std::future::IntoFuture;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context};
use tokio::sync::{watch, Notify};

use crate::atproto::{AtprotoClient, AtprotoEndpoints};
use crate::content::image::ImageModel;
use crate::content::text::TextModel;
use crate::content::ContentStore;
use crate::feedback::FeedbackLog;
use crate::ingest::{self, IngestOptions};
use crate::model::embeddings::Embeddings;
use crate::model::rank::RankOptions;
use crate::model::subscribers::Subscriber;
use crate::model::Model;
use crate::{capture, util};

use auth::Verifier;
use state::AppState;

mod auth;
mod reader;
mod state;
mod xrpc;

/// How many posts we rank at once. Once a viewer scrolls through all of them, they get a new feed.
const FEED_LENGTH: usize = 300;

const MIN_LIKES: u32 = 2;
const MAX_POSTS_PER_AUTHOR: usize = 2;

/// How often to forget old data and save the subscribers.
const MAINTENANCE_INTERVAL: Duration = Duration::from_secs(10 * 60);

const MICROSECONDS_PER_HOUR: u64 = 3_600_000_000;

pub struct ServeOptions {
    pub ingest: IngestOptions,
    pub endpoints: AtprotoEndpoints,
    pub model_directory: PathBuf,
    pub text_model_directory: PathBuf,
    pub image_model_directory: PathBuf,

    /// The public hostname of the server, e.g. `atlas.ascpixi.dev`.
    pub hostname: String,

    /// The DID of the account that the feed is published on.
    pub publisher_did: String,

    pub feed_rkey: String,
    pub listen: SocketAddr,

    /// Allows requests to choose who the feed is for.
    pub dev: bool,

    /// How old a post can be before we stop recommending it.
    pub window: Duration,

    pub out_of_network_share: f32,
    pub max_feedback_bytes: Option<u64>
}

pub async fn run(options: ServeOptions) -> anyhow::Result<()> {
    if options.dev && !options.listen.ip().is_loopback() {
        bail!("--dev can only be used with a loopback address (e.g. 127.0.0.1)");
    }

    let embeddings = Arc::new(Embeddings::load(&options.model_directory)?);
    log::info!("Loaded the embeddings of {} authors.", embeddings.len());

    let text_model = TextModel::load(&options.text_model_directory)?;
    let image_model = ImageModel::load(&options.image_model_directory)?;

    let mut ingest_options = options.ingest;
    let data_directory = ingest_options.data_directory.clone();
    let window_start_us = util::now_us().saturating_sub(options.window.as_micros() as u64);

    let distrusted_path = data_directory.join("distrusted.json.zst");
    let distrusted = util::load_compressed(&distrusted_path)?;

    let mut model = Model::new(embeddings.clone(), options.window, distrusted);
    let last_event_us = replay_captured_events(&mut model, &data_directory.join("events"), window_start_us)?;

    // Jetstream sends us everything that happened after the last captured event.
    ingest_options.start_cursor = Some(last_event_us.unwrap_or(window_start_us));

    let subscribers_path = data_directory.join("subscribers.json.zst");
    let subscribers: HashMap<String, Subscriber> = util::load_compressed(&subscribers_path)?;
    log::info!("Loaded {} subscribers.", subscribers.len());

    let content_path = data_directory.join("content.json.zst");
    let content: ContentStore = util::load_compressed(&content_path).unwrap_or_else(|err| {
        log::warn!("We'll have to read all posts again: {err:#}");
        ContentStore::default()
    });

    let state = Arc::new(AppState {
        model: model.into(),
        embeddings,
        text_model,
        image_model,
        content: content.into(),
        subscribers: subscribers.into(),
        imports: HashMap::new().into(),
        subscriber_added: Notify::new(),
        sessions: HashMap::new().into(),
        feedback: FeedbackLog::open(&data_directory.join("feedback"), options.max_feedback_bytes)?,
        client: AtprotoClient::new(options.endpoints),
        verifier: Verifier::default(),
        feed_uri: format!("at://{}/app.bsky.feed.generator/{}", options.publisher_did, options.feed_rkey),
        hostname: options.hostname,
        dev: options.dev,
        rank: RankOptions {
            min_likes: MIN_LIKES,
            out_of_network_share: options.out_of_network_share,
            max_per_author: MAX_POSTS_PER_AUTHOR,
            length: FEED_LENGTH
        },
        subscribers_path,
        content_path,
        distrusted_path
    });

    let listener = tokio::net::TcpListener::bind(options.listen)
        .await
        .with_context(|| format!("Could not listen on {}.", options.listen))?;

    log::info!("Serving {} on http://{}.", state.feed_uri, options.listen);

    let maintenance = tokio::spawn(run_maintenance(state.clone()));
    let reader = tokio::spawn(state.clone().read_ahead());
    let (stop_sender, mut stop_receiver) = watch::channel(false);

    let server = axum::serve(listener, xrpc::router(state.clone()))
        .with_graceful_shutdown(async move {
            let _ = stop_receiver.wait_for(|stop| *stop).await;
        });

    // This completes when the process is asked to stop, or if we can't save events anymore. In both
    // cases, the server has to stop as well.
    let ingest = async {
        let result = ingest::run(ingest_options, |event| state.apply_event(event)).await;
        let _ = stop_sender.send(true);
        result
    };

    let (server_result, ingest_result) = tokio::join!(server.into_future(), ingest);
    maintenance.abort();
    reader.abort();

    let save_result = state.save_subscribers();
    let save_content_result = state.save_content();
    let save_distrusted_result = state.save_distrusted();
    let feedback_result = state.feedback.close();

    server_result.context("The server failed.")?;
    ingest_result?;
    save_result.context("Could not save the subscribers.")?;
    save_content_result.context("Could not save the content of posts.")?;
    save_distrusted_result.context("Could not save the distrusted accounts.")?;
    feedback_result
}

/// Applies all captured events since `since_us` to the model. Returns the time of the last one, if any.
fn replay_captured_events(model: &mut Model, directory: &Path, since_us: u64) -> anyhow::Result<Option<u64>> {
    let mut last_event_us = None;

    for (start_us, path) in capture::complete_files(directory)? {
        // Each file has at most an hour of events.
        if start_us + MICROSECONDS_PER_HOUR < since_us {
            continue;
        }

        log::info!("Replaying {}...", path.display());

        for event in capture::read_events(&path)? {
            let event = event.with_context(|| format!("The capture file {} is corrupted.", path.display()))?;

            if event.time_us >= since_us {
                model.apply(&event);
                last_event_us = Some(event.time_us);
            }
        }
    }

    Ok(last_event_us)
}

async fn run_maintenance(state: Arc<AppState>) {
    let mut interval = tokio::time::interval(MAINTENANCE_INTERVAL);

    loop {
        interval.tick().await;

        let state = state.clone();
        if let Err(err) = tokio::task::spawn_blocking(move || state.maintain()).await {
            log::error!("Maintenance failed: {err}");
        }
    }
}
