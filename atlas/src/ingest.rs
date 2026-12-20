use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::header::{HeaderValue, USER_AGENT};
use tokio_tungstenite::tungstenite::Message;

use crate::capture::Capture;
use crate::jetstream::{self, Event};
use crate::stats::Stats;
use crate::util;

/// If Jetstream doesn't send us anything for this long, we assume the connection is dead.
const READ_TIMEOUT: Duration = Duration::from_secs(60);

const MIN_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const MAX_RECONNECT_DELAY: Duration = Duration::from_secs(60);

/// A connection that lasted at least this long is considered healthy and resets the reconnection backoff.
const HEALTHY_CONNECTION_DURATION: Duration = Duration::from_secs(60);

/// How many events may wait to be written to disk. When the disk can't keep up, we stop
/// reading from the socket, and Jetstream buffers for us instead.
const CAPTURE_QUEUE_CAPACITY: usize = 16_384;

pub struct IngestOptions {
    pub instances: Vec<String>,
    pub data_directory: PathBuf,
    pub capture: bool,
    pub max_capture_bytes: Option<u64>,
    pub include_text: bool,
    pub stats_interval: Duration,

    /// The Jetstream cursor to start from. Overrides the cursor of the capture.
    pub start_cursor: Option<u64>
}

pub async fn run(options: IngestOptions, mut on_event: impl FnMut(&Event)) -> anyhow::Result<()> {
    std::fs::create_dir_all(&options.data_directory)
        .with_context(|| format!("Could not create the data directory {}.", options.data_directory.display()))?;

    let mut stats = Stats::new(options.stats_interval, Some(options.data_directory.clone()));
    let mut cursor = options.start_cursor;

    // Disk writes and compression happen on their own thread so that they never stall the async runtime
    let mut capture_thread = None;
    let mut capture_queue = None;

    if options.capture {
        let capture_directory = options.data_directory.join("events");
        let (capture, resume_cursor) = Capture::open(&capture_directory, options.max_capture_bytes)?;

        if let (None, Some(resume_cursor)) = (cursor, resume_cursor) {
            cursor = Some(resume_cursor);
            log::info!("Resuming the capture from cursor {resume_cursor}.");
        }

        let (sender, receiver) = mpsc::channel(CAPTURE_QUEUE_CAPACITY);
        capture_queue = Some(sender);
        capture_thread = Some(std::thread::spawn(move || write_captured_events(capture, receiver)));
    }

    let mut instance_index = 0;
    let mut reconnect_delay = MIN_RECONNECT_DELAY;

    loop {
        let instance = &options.instances[instance_index];
        let connected_at = Instant::now();

        let stream_result = tokio::select! {
            result = stream_events(
                instance,
                &mut cursor,
                &mut stats,
                capture_queue.as_ref(),
                options.include_text,
                &mut on_event
            ) => result,

            _ = util::shutdown_signal() => break
        };

        if let Err(err) = stream_result {
            log::warn!("Lost the connection to {instance}: {err:#}");
        }

        if capture_queue.as_ref().is_some_and(|queue| queue.is_closed()) {
            break;
        }

        if connected_at.elapsed() >= HEALTHY_CONNECTION_DURATION {
            reconnect_delay = MIN_RECONNECT_DELAY;
        }

        instance_index = (instance_index + 1) % options.instances.len();
        log::info!("Reconnecting to {} in {reconnect_delay:?}.", options.instances[instance_index]);

        tokio::select! {
            _ = tokio::time::sleep(reconnect_delay) => {},
            _ = util::shutdown_signal() => break
        };

        reconnect_delay = (reconnect_delay * 2).min(MAX_RECONNECT_DELAY);
    }

    log::info!("Shutting down...");
    stats.finish();

    // Dropping the queue lets the capture thread drain what's left and close its file.
    drop(capture_queue);
    if let Some(capture_thread) = capture_thread {
        capture_thread
            .join()
            .expect("The capture thread should never panic.")
            .context("Could not finish writing the captured events.")?;
    }

    Ok(())
}

/// Streams events from a Jetstream instance until the connection fails.
async fn stream_events(
    instance: &str,
    cursor: &mut Option<u64>,
    stats: &mut Stats,
    capture_queue: Option<&mpsc::Sender<Event>>,
    include_text: bool,
    on_event: &mut impl FnMut(&Event)
) -> anyhow::Result<()> {
    let mut request = jetstream::subscribe_url(instance, *cursor).into_client_request()?;
    request.headers_mut().insert(USER_AGENT, HeaderValue::from_static(util::USER_AGENT));

    let (mut socket, _) = tokio_tungstenite::connect_async(request).await?;
    log::info!("Connected to {instance}.");

    loop {
        let message = tokio::time::timeout(READ_TIMEOUT, socket.next())
            .await
            .context("Jetstream stopped sending events.")?;

        let text = match message {
            Some(Ok(Message::Text(text))) => text,
            Some(Ok(Message::Close(frame))) => bail!("The server closed the connection ({frame:?})."),
            Some(Ok(_)) => continue,
            Some(Err(err)) => return Err(err.into()),
            None => bail!("The connection ended.")
        };

        match jetstream::parse_message(&text, include_text) {
            Ok(event) => {
                stats.record(&event, text.len());
                *cursor = Some(event.time_us);
                on_event(&event);

                if let Some(capture_queue) = capture_queue {
                    capture_queue.send(event).await.context("The capture thread has stopped.")?;
                }
            }

            Err(reason) => stats.record_skipped(reason, text.len())
        }

        stats.report_if_due();
    }
}

fn write_captured_events(mut capture: Capture, mut queue: mpsc::Receiver<Event>) -> anyhow::Result<()> {
    while let Some(event) = queue.blocking_recv() {
        capture.write(&event)?;
    }

    capture.close()
}
