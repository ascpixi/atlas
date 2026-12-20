use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use chrono::{DateTime, Local, Utc};
use clap::{Parser, Subcommand};
use log::LevelFilter;

mod atproto;
mod capture;
mod ingest;
mod jetstream;
mod model;
mod stats;
mod util;

const BYTES_PER_GIBIBYTE: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Parser)]
#[command(version, about = "A personalized Bluesky feed.")]
struct Cli {
    /// The directory to store logs in.
    #[arg(long, default_value = "./logs", global = true)]
    log_dir: PathBuf,

    #[command(subcommand)]
    command: Command
}

#[derive(Subcommand)]
enum Command {
    Ingest {
        /// The directory to store captured events and statistics in.
        #[arg(long, default_value = "./data")]
        data_dir: PathBuf,

        /// Don't save any events and only measure how many there are.
        #[arg(long)]
        no_capture: bool,

        /// Delete the oldest events once they take up more than this many GiB.
        #[arg(long)]
        max_capture_gib: Option<f64>,

        /// Don't save the text of posts
        #[arg(long)]
        no_text: bool,

        /// How often to log the amount of events, in seconds.
        #[arg(long, default_value_t = 60)]
        stats_interval: u64,

        /// The Jetstream instance to use. Can be given multiple times, in which case we switch
        /// to the next one when a connection fails. Defaults to the ones ran by Bluesky.
        #[arg(long = "jetstream")]
        jetstream_instances: Vec<String>,

        /// The point in time to start from (e.g. "2026-12-18T00:00:00Z"). Do note that Jetstream
        /// only goes back about a day and a half. Defaults to where the last capture left off.
        #[arg(long)]
        from: Option<DateTime<Utc>>
    },

    /// Downloads the repository of an account.
    InspectRepo {
        /// The DID or handle of the account.
        actor: String,

        #[arg(long, default_value = "https://bsky.network")]
        relay: String,

        #[arg(long, default_value = "https://plc.directory")]
        plc_directory: String,

        #[arg(long, default_value = "https://public.api.bsky.app")]
        appview: String
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    setup_logging(&cli.log_dir)?;

    match cli.command {
        Command::Ingest {
            data_dir,
            no_capture,
            max_capture_gib,
            no_text,
            stats_interval,
            jetstream_instances,
            from
        } => {
            let instances = if jetstream_instances.is_empty() {
                jetstream::PUBLIC_INSTANCES.iter().map(|instance| instance.to_string()).collect()
            } else {
                jetstream_instances
            };

            ingest::run(ingest::IngestOptions {
                instances,
                data_directory: data_dir,
                capture: !no_capture,
                max_capture_bytes: max_capture_gib.map(|gib| (gib * BYTES_PER_GIBIBYTE) as u64),
                include_text: !no_text,
                stats_interval: Duration::from_secs(stats_interval),
                start_cursor: from.map(|time| time.timestamp_micros() as u64)
            }).await
        }

        Command::InspectRepo { actor, relay, plc_directory, appview } => {
            let client = atproto::AtprotoClient::new(atproto::AtprotoEndpoints {
                relay,
                plc_directory,
                appview
            });

            inspect_repo(&client, &actor).await
        }
    }
}

async fn inspect_repo(client: &atproto::AtprotoClient, actor: &str) -> anyhow::Result<()> {
    let did = if actor.starts_with("did:") {
        actor.to_string()
    } else {
        client.resolve_handle(actor).await
            .with_context(|| format!("Could not resolve the handle {actor}."))?
    };

    log::info!("Downloading the repository of {did}...");
    let car = client.download_repo(&did).await?;
    let records = atproto::repo::read_records(car)?;

    let replies = records.posts.iter().filter(|post| post.reply_parent.is_some()).count();
    let newest_like = records.likes.iter().map(|like| like.created_at).max();
    let newest_post = records.posts.iter().max_by_key(|post| post.created_at);

    println!("Repository of {did}:");
    println!("  {} posts ({replies} are replies)", records.posts.len());
    println!("  {} likes (newest: {newest_like:?})", records.likes.len());
    println!("  {} reposts", records.reposts.len());
    println!("  {} follows", records.follows.len());
    println!("  {} blocks", records.blocks.len());
    println!("  {} malformed records", records.malformed);

    if let Some(post) = newest_post {
        println!("Newest post: at://{did}/{}/{} ({})", atproto::POST_COLLECTION, post.rkey, post.created_at);
    }

    Ok(())
}

fn setup_logging(log_dir: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(log_dir)
        .with_context(|| format!("Could not create the log directory {}.", log_dir.display()))?;

    let latest_path = log_dir.join("latest.log");
    if latest_path.is_file() {
        let timestamp = Local::now().format("%Y-%m-%d_%H-%M-%S");
        std::fs::rename(&latest_path, log_dir.join(format!("{timestamp}.log")))
            .context("Could not rotate the previous log file.")?;
    }

    fern::Dispatch::new()
        .format(|out, message, record| {
            out.finish(format_args!(
                "[{time}] ({component}: {level}): {message}",
                time = Local::now().format("%H:%M:%S"),
                component = record.target(),
                level = record.level(),
                message = message
            ))
        })
        .level(LevelFilter::Info)
        .chain(fern::log_file(latest_path)?)
        .chain(std::io::stdout())
        .apply()
        .context("Could not set up logging.")?;

    Ok(())
}
