use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::Context;
use chrono::{DateTime, NaiveDateTime, Utc};
use serde::Serialize;

use crate::jetstream::Event;

const MICROSECONDS_PER_HOUR: u64 = 3_600_000_000;

const ZSTD_LEVEL: i32 = 3; // 3 seems to be the sweet spot for JSON while keeping CPU usage low

const COMPLETE_SUFFIX: &str = ".ndjson.zst";
const PARTIAL_SUFFIX: &str = ".ndjson.zst.partial";
const FILE_PREFIX: &str = "events-";
const FILE_TIME_FORMAT: &str = "%Y-%m-%dT%H-%M-%S";

/// Stores the `time_us` of the last event in the last complete file, so that we can resume
/// from there after a clean shutdown.
const CURSOR_FILE_NAME: &str = "cursor";

struct OpenFile {
    hour: u64,
    partial_path: PathBuf,
    complete_path: PathBuf,
    encoder: zstd::Encoder<'static, BufWriter<File>>,
    last_time_us: u64
}

pub struct Capture {
    directory: PathBuf,

    /// Once complete capture files take up more than this many bytes in total, we delete
    /// the oldest ones.
    max_total_bytes: Option<u64>,

    current: Option<OpenFile>
}

impl Capture {
    /// Opens a capture directory, creating it if needed. Also returns the Jetstream cursor
    /// that capturing should resume from, if there is one.
    pub fn open(directory: &Path, max_total_bytes: Option<u64>) -> anyhow::Result<(Capture, Option<u64>)> {
        fs::create_dir_all(directory)
            .with_context(|| format!("Could not create the capture directory {}.", directory.display()))?;

        let resume_cursor = recover_interrupted_files(directory)?
            .or(read_cursor(directory)?);

        let capture = Capture {
            directory: directory.to_path_buf(),
            max_total_bytes,
            current: None
        };

        Ok((capture, resume_cursor))
    }

    pub fn write(&mut self, event: &Event) -> anyhow::Result<()> {
        self.write_record(event.time_us, event)
    }

    /// Writes anything that can be serialized, and that happened at `time_us`. Records should be written
    /// from the oldest to the newest.
    pub fn write_record(&mut self, time_us: u64, record: &impl Serialize) -> anyhow::Result<()> {
        let hour = time_us / MICROSECONDS_PER_HOUR;

        let is_new_hour = self.current.as_ref().is_none_or(|file| file.hour != hour);
        if is_new_hour {
            self.finish_current()?;
            self.current = Some(self.create_file(time_us)?);
        }

        let file = self.current.as_mut().expect("A capture file was opened above.");

        serde_json::to_writer(&mut file.encoder, record)?;
        file.encoder.write_all(b"\n")?;
        file.last_time_us = time_us;

        Ok(())
    }

    /// Writes everything to disk.
    pub fn flush(&mut self) -> anyhow::Result<()> {
        if let Some(file) = &mut self.current {
            file.encoder.flush()?;
        }

        Ok(())
    }

    /// Completes the file that is currently being written. Must be called before exiting,
    /// or the last file will be discarded the next time the capture directory is opened.
    pub fn close(mut self) -> anyhow::Result<()> {
        self.finish_current()
    }

    fn create_file(&self, first_time_us: u64) -> anyhow::Result<OpenFile> {
        let name = format!("{FILE_PREFIX}{}", format_file_time(first_time_us));
        let partial_path = self.directory.join(format!("{name}{PARTIAL_SUFFIX}"));
        let complete_path = self.directory.join(format!("{name}{COMPLETE_SUFFIX}"));

        let file = File::create(&partial_path)
            .with_context(|| format!("Could not create the capture file {}.", partial_path.display()))?;

        Ok(OpenFile {
            hour: first_time_us / MICROSECONDS_PER_HOUR,
            partial_path,
            complete_path,
            encoder: zstd::Encoder::new(BufWriter::new(file), ZSTD_LEVEL)?,
            last_time_us: first_time_us
        })
    }

    fn finish_current(&mut self) -> anyhow::Result<()> {
        let Some(file) = self.current.take() else {
            return Ok(());
        };

        file.encoder.finish()?.flush()?;
        fs::rename(&file.partial_path, &file.complete_path)?;
        write_cursor(&self.directory, file.last_time_us)?;

        log::info!("Completed the capture file {}.", file.complete_path.display());

        if let Some(max_total_bytes) = self.max_total_bytes {
            enforce_size_limit(&self.directory, max_total_bytes)?;
        }

        Ok(())
    }
}

/// Returns the paths of all complete capture files, along with when they start, oldest first.
pub fn complete_files(directory: &Path) -> anyhow::Result<Vec<(u64, PathBuf)>> {
    if !directory.exists() {
        return Ok(Vec::new());
    }

    let mut files = Vec::new();
    for name in capture_files(directory, COMPLETE_SUFFIX)? {
        let time_text = &name[FILE_PREFIX.len()..name.len() - COMPLETE_SUFFIX.len()];

        if let Some(start_us) = parse_file_time(time_text) {
            files.push((start_us, directory.join(name)));
        }
    }

    Ok(files)
}

/// Reads all events from a complete capture file.
pub fn read_events(path: &Path) -> anyhow::Result<impl Iterator<Item = anyhow::Result<Event>>> {
    let file = File::open(path)
        .with_context(|| format!("Could not open the capture file {}.", path.display()))?;

    let reader = BufReader::new(zstd::Decoder::new(file)?);
    Ok(reader.lines().map(|line| Ok(serde_json::from_str(&line?)?)))
}

fn format_file_time(time_us: u64) -> String {
    DateTime::<Utc>::from_timestamp_micros(time_us as i64)
        .unwrap_or_default()
        .format(FILE_TIME_FORMAT)
        .to_string()
}

fn parse_file_time(text: &str) -> Option<u64> {
    let time = NaiveDateTime::parse_from_str(text, FILE_TIME_FORMAT).ok()?;
    Some(time.and_utc().timestamp_micros() as u64)
}

/// Returns the sorted names of all files in `directory` that end with `suffix`.
fn capture_files(directory: &Path, suffix: &str) -> anyhow::Result<Vec<String>> {
    let mut names = Vec::new();

    for entry in fs::read_dir(directory)? {
        let name = entry?.file_name().to_string_lossy().into_owned();

        if name.starts_with(FILE_PREFIX) && name.ends_with(suffix) {
            names.push(name);
        }
    }

    names.sort();
    Ok(names)
}

/// Completes all files that weren't closed properly (e.g. because of a crash), keeping everything that
/// can still be read. Must be called before `Capture::open`.
pub fn salvage_interrupted_files(directory: &Path) -> anyhow::Result<()> {
    if !directory.exists() {
        return Ok(());
    }

    for name in capture_files(directory, PARTIAL_SUFFIX)? {
        let partial_path = directory.join(&name);
        let complete_path = partial_path.with_extension("");
        let temporary_path = partial_path.with_extension("tmp");

        // The end of the file is usually missing, so it's normal for this to stop with an error.
        let reader = BufReader::new(zstd::Decoder::new(File::open(&partial_path)?)?);
        let lines: Vec<String> = reader.lines().map_while(Result::ok).collect();

        if !lines.is_empty() {
            let mut encoder = zstd::Encoder::new(BufWriter::new(File::create(&temporary_path)?), ZSTD_LEVEL)?;
            for line in &lines {
                writeln!(encoder, "{line}")?;
            }

            encoder.finish()?.flush()?;
            fs::rename(&temporary_path, &complete_path)?;
        }

        fs::remove_file(&partial_path)?;
        log::info!("Saved {} records from the incomplete file {name}.", lines.len());
    }

    Ok(())
}

fn recover_interrupted_files(directory: &Path) -> anyhow::Result<Option<u64>> {
    let interrupted = capture_files(directory, PARTIAL_SUFFIX)?;

    let mut resume_cursor = None;
    for name in &interrupted {
        log::warn!("Discarding the incomplete capture file {name}; its events will be captured again.");
        fs::remove_file(directory.join(name))?;

        let time_text = &name[FILE_PREFIX.len()..name.len() - PARTIAL_SUFFIX.len()];
        resume_cursor = resume_cursor.or(parse_file_time(time_text));
    }

    Ok(resume_cursor)
}

fn read_cursor(directory: &Path) -> anyhow::Result<Option<u64>> {
    let path = directory.join(CURSOR_FILE_NAME);
    if !path.exists() {
        return Ok(None);
    }

    let text = fs::read_to_string(&path)?;
    let cursor = text.trim().parse()
        .with_context(|| format!("The cursor file {} is corrupted; delete it to start from the live stream.", path.display()))?;

    Ok(Some(cursor))
}

fn write_cursor(directory: &Path, cursor: u64) -> anyhow::Result<()> {
    // We write to a temporary file first, so that a crash can never leave a half-written cursor behind.
    let temporary_path = directory.join(format!("{CURSOR_FILE_NAME}.tmp"));
    fs::write(&temporary_path, cursor.to_string())?;
    fs::rename(&temporary_path, directory.join(CURSOR_FILE_NAME))?;
    Ok(())
}

fn enforce_size_limit(directory: &Path, max_total_bytes: u64) -> anyhow::Result<()> {
    let names = capture_files(directory, COMPLETE_SUFFIX)?;

    let mut sizes = Vec::with_capacity(names.len());
    for name in &names {
        sizes.push(fs::metadata(directory.join(name))?.len());
    }

    let mut total_bytes: u64 = sizes.iter().sum();

    for (name, size) in names.iter().zip(sizes) {
        if total_bytes <= max_total_bytes {
            break;
        }

        log::info!("Deleting {name} to stay within the capture size limit.");
        fs::remove_file(directory.join(name))?;
        total_bytes -= size;
    }

    Ok(())
}
