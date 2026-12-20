use std::collections::{BTreeMap, HashSet};
use std::fs::OpenOptions;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, NaiveDate, Utc};
use serde::Serialize;

use crate::jetstream::{Event, EventKind, Operation, Skipped};

const SECONDS_PER_DAY: f64 = 86_400.0;
const DAILY_STATS_FILE_NAME: &str = "daily-stats.ndjson";

/// Event counts, indexed by `EventKind` then by `Operation`
#[derive(Default, Clone, Copy)]
struct Counts([[u64; 3]; EventKind::ALL.len()]);

impl Counts {
    fn add(&mut self, kind: EventKind, op: Operation) {
        self.0[kind as usize][op as usize] += 1;
    }

    fn get(&self, kind: EventKind, op: Operation) -> u64 {
        self.0[kind as usize][op as usize]
    }

    fn by_kind(&self, op: Operation) -> Vec<(&'static str, u64)> {
        EventKind::ALL
            .iter()
            .map(|&kind| (kind.name(), self.get(kind, op)))
            .collect()
    }
}

/// Totals for a single UTC day.
#[derive(Default)]
struct Day {
    counts: Counts,
    bytes_received: u64,

    // We only keep hashes of DIDs and URIs here because we need to know how many distinct values
    // there are. With 64-bit hashes, collisions are very much negligible at the scale of Bluesky.
    likers: HashSet<u64>,
    liked_posts: HashSet<u64>,
    posters: HashSet<u64>,

    /// Whether we observed this day from its very beginning, i.e. whether the totals cover the full day.
    observed_from_start: bool
}

#[derive(Serialize)]
struct DaySummary {
    date: NaiveDate,
    complete: bool,
    created: BTreeMap<&'static str, u64>,
    updated: BTreeMap<&'static str, u64>,
    deleted: BTreeMap<&'static str, u64>,
    distinct_likers: usize,
    distinct_liked_posts: usize,
    distinct_posters: usize,
    bytes_received: u64
}

pub struct Stats {
    report_interval: Duration,
    interval_started: Instant,
    interval_counts: Counts,
    interval_bytes: u64,
    interval_malformed: u64,
    last_event_time_us: Option<u64>,

    current_date: Option<NaiveDate>,
    day: Day,

    /// Where to append a summary of each day. If `None`, summaries are only logged.
    daily_stats_path: Option<PathBuf>
}

impl Stats {
    pub fn new(report_interval: Duration, data_directory: Option<PathBuf>) -> Stats {
        Stats {
            report_interval,
            interval_started: Instant::now(),
            interval_counts: Counts::default(),
            interval_bytes: 0,
            interval_malformed: 0,
            last_event_time_us: None,
            current_date: None,
            day: Day::default(),
            daily_stats_path: data_directory.map(|directory| directory.join(DAILY_STATS_FILE_NAME))
        }
    }

    pub fn record(&mut self, event: &Event, message_bytes: usize) {
        self.roll_over_day_if_needed(event.time_us);

        self.interval_counts.add(event.kind, event.op);
        self.interval_bytes += message_bytes as u64;
        self.last_event_time_us = Some(event.time_us);

        self.day.counts.add(event.kind, event.op);
        self.day.bytes_received += message_bytes as u64;

        if event.op == Operation::Create {
            match event.kind {
                EventKind::Like => {
                    self.day.likers.insert(hash_of(&event.did));

                    if let Some(subject) = &event.subject {
                        self.day.liked_posts.insert(hash_of(subject));
                    }
                }

                EventKind::Post => {
                    self.day.posters.insert(hash_of(&event.did));
                }

                _ => {}
            }
        }
    }

    pub fn record_skipped(&mut self, reason: Skipped, message_bytes: usize) {
        self.interval_bytes += message_bytes as u64;
        self.day.bytes_received += message_bytes as u64;

        if let Skipped::Malformed = reason {
            self.interval_malformed += 1;
        }
    }

    /// Logs the rates of the current interval if it's over, and starts a new one.
    pub fn report_if_due(&mut self) {
        let elapsed = self.interval_started.elapsed();
        if elapsed < self.report_interval {
            return;
        }

        let seconds = elapsed.as_secs_f64();

        let rates: Vec<String> = self.interval_counts
            .by_kind(Operation::Create)
            .into_iter()
            .map(|(name, count)| {
                let per_second = count as f64 / seconds;
                format!("{per_second:.1} {name}/s (~{}/day)", format_count(per_second * SECONDS_PER_DAY))
            })
            .collect();

        let mebibytes_per_second = self.interval_bytes as f64 / seconds / (1024.0 * 1024.0);

        log::info!(
            "{}; {mebibytes_per_second:.2} MiB/s received, {:.1}s behind live, {} malformed messages.",
            rates.join(", "),
            self.lag_seconds().unwrap_or(f64::NAN),
            self.interval_malformed
        );

        self.interval_started = Instant::now();
        self.interval_counts = Counts::default();
        self.interval_bytes = 0;
        self.interval_malformed = 0;
    }

    /// Writes the summary of the current (partial) day. Call this before exiting.
    pub fn finish(&mut self) {
        if let Some(date) = self.current_date {
            self.write_day_summary(date, false);
        }
    }

    fn lag_seconds(&self) -> Option<f64> {
        let last_event_time_us = self.last_event_time_us?;
        let now_us = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_micros() as u64;
        Some(now_us.saturating_sub(last_event_time_us) as f64 / 1_000_000.0)
    }

    fn roll_over_day_if_needed(&mut self, time_us: u64) {
        let date = DateTime::<Utc>::from_timestamp_micros(time_us as i64)
            .unwrap_or_default()
            .date_naive();

        let Some(current_date) = self.current_date else {
            self.current_date = Some(date);
            return;
        };

        // Jetstream events arrive roughly in order, but not exactly.
        // We attribute stragglers from the previous day to the current one.
        if date <= current_date {
            return;
        }

        self.write_day_summary(current_date, true);

        self.current_date = Some(date);
        self.day = Day {
            observed_from_start: true,
            ..Day::default()
        };
    }

    fn write_day_summary(&mut self, date: NaiveDate, day_ended: bool) {
        let summary = DaySummary {
            date,
            complete: day_ended && self.day.observed_from_start,
            created: self.day.counts.by_kind(Operation::Create).into_iter().collect(),
            updated: self.day.counts.by_kind(Operation::Update).into_iter().collect(),
            deleted: self.day.counts.by_kind(Operation::Delete).into_iter().collect(),
            distinct_likers: self.day.likers.len(),
            distinct_liked_posts: self.day.liked_posts.len(),
            distinct_posters: self.day.posters.len(),
            bytes_received: self.day.bytes_received
        };

        let line = serde_json::to_string(&summary).expect("Day summaries are always serializable.");
        log::info!("Summary of {date}: {line}");

        let Some(path) = &self.daily_stats_path else {
            return;
        };

        let appended = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut file| writeln!(file, "{line}"));

        if let Err(err) = appended {
            log::error!("Could not append the summary of {date} to {}: {err}", path.display());
        }
    }
}

fn hash_of(value: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Formats a count with a metric suffix, e.g. `1.2M` for 1,234,567.
fn format_count(count: f64) -> String {
    match count {
        c if c >= 1e9 => format!("{:.1}B", c / 1e9),
        c if c >= 1e6 => format!("{:.1}M", c / 1e6),
        c if c >= 1e3 => format!("{:.1}K", c / 1e3),
        c => format!("{c:.0}")
    }
}
