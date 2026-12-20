use std::path::Path;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Context;
use parking_lot::Mutex;
use serde::Serialize;

use crate::capture::{self, Capture};
use crate::model::rank::Source;

/// How often to write everything to disk.
const FLUSH_INTERVAL: Duration = Duration::from_secs(5);

/// Represents a single line in the feedback log.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Record {
    /// We sent a page of the feed to someone.
    Served {
        time_us: u64,

        /// The DID of the viewer, or `None` if they're logged out.
        #[serde(skip_serializing_if = "Option::is_none")]
        viewer: Option<String>,

        request_id: String,

        /// How many posts of the same feed come before this page.
        offset: usize,

        items: Vec<ServedItem>
    },

    /// A viewer interacted with a post, as reported through `app.bsky.feed.sendInteractions`.
    Interaction {
        time_us: u64,
        viewer: String,
        post: String,

        /// The name of the interaction, e.g. `app.bsky.feed.defs#requestLess`.
        event: String,

        /// The `request_id` of the page that the post was on.
        #[serde(skip_serializing_if = "Option::is_none")]
        request_id: Option<String>
    }
}

impl Record {
    fn time_us(&self) -> u64 {
        match self {
            Record::Served { time_us, .. } | Record::Interaction { time_us, .. } => *time_us
        }
    }
}

#[derive(Serialize)]
pub struct ServedItem {
    pub post: String,
    pub source: Source,
    pub score: f32
}

/// Stores the posts we recommended, and what people did with them. Records are written on a separate
/// thread, so that requests never have to wait for the disk.
pub struct FeedbackLog {
    queue: Mutex<Option<mpsc::Sender<Record>>>,
    writer: Mutex<Option<JoinHandle<anyhow::Result<()>>>>
}

impl FeedbackLog {
    /// Opens the log in `directory`. The oldest files are deleted once they take up more than
    /// `max_total_bytes`.
    pub fn open(directory: &Path, max_total_bytes: Option<u64>) -> anyhow::Result<FeedbackLog> {
        capture::salvage_interrupted_files(directory)?;

        let (capture, _) = Capture::open(directory, max_total_bytes)?;
        let (sender, receiver) = mpsc::channel();
        let writer = std::thread::spawn(move || write_records(capture, receiver));

        Ok(FeedbackLog {
            queue: Mutex::new(Some(sender)),
            writer: Mutex::new(Some(writer))
        })
    }

    pub fn write(&self, record: Record) {
        let sent = self.queue.lock().as_ref().is_some_and(|queue| queue.send(record).is_ok());

        if !sent {
            log::warn!("Could not save a feedback record, as the feedback log is closed.");
        }
    }

    /// Writes everything that's still in the queue, and completes the current file. Must be called
    /// before exiting.
    pub fn close(&self) -> anyhow::Result<()> {
        // The writer stops once there is nothing left to receive, and no one left to send.
        drop(self.queue.lock().take());

        let Some(writer) = self.writer.lock().take() else {
            return Ok(());
        };

        writer
            .join()
            .expect("The feedback writer should never panic.")
            .context("Could not finish writing the feedback log.")
    }
}

fn write_records(mut capture: Capture, queue: mpsc::Receiver<Record>) -> anyhow::Result<()> {
    let mut flushed_at = Instant::now();

    loop {
        match queue.recv_timeout(FLUSH_INTERVAL) {
            Ok(record) => capture.write_record(record.time_us(), &record)?,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return capture.close()
        }

        if flushed_at.elapsed() >= FLUSH_INTERVAL {
            capture.flush()?;
            flushed_at = Instant::now();
        }
    }
}
