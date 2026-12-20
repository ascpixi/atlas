use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use chrono::{DateTime, Local, Utc};
use clap::{Parser, Subcommand};
use log::LevelFilter;

mod atproto;
mod capture;
mod content;
mod feedback;
mod ingest;
mod jetstream;
mod model;
mod server;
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

/// The arguments shared by all commands that use Jetstream.
#[derive(clap::Args)]
struct StreamArgs {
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
    jetstream_instances: Vec<String>
}

impl StreamArgs {
    fn into_options(self, start_cursor: Option<u64>) -> ingest::IngestOptions {
        let instances = if self.jetstream_instances.is_empty() {
            jetstream::PUBLIC_INSTANCES.iter().map(|instance| instance.to_string()).collect()
        } else {
            self.jetstream_instances
        };

        ingest::IngestOptions {
            instances,
            data_directory: self.data_dir,
            capture: !self.no_capture,
            max_capture_bytes: self.max_capture_gib.map(gibibytes_to_bytes),
            include_text: !self.no_text,
            stats_interval: Duration::from_secs(self.stats_interval),
            start_cursor
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Captures posts, likes, and other events from Jetstream.
    Ingest {
        #[command(flatten)]
        stream: StreamArgs,

        /// The point in time to start from (e.g. "2026-12-18T00:00:00Z"). Do note that Jetstream
        /// only goes back about a day and a half. Defaults to where the last capture left off.
        #[arg(long)]
        from: Option<DateTime<Utc>>
    },

    /// Serves the feed.
    Serve {
        #[command(flatten)]
        stream: StreamArgs,

        /// The directory of the trained model.
        #[arg(long)]
        model: PathBuf,

        /// The directory of the text model.
        #[arg(long)]
        text_model: PathBuf,

        /// The directory of the image model.
        #[arg(long)]
        image_model: PathBuf,

        /// The public hostname of the server, e.g. "atlas.ascpixi.dev".
        #[arg(long)]
        hostname: String,

        /// The DID of the account that the feed is published on.
        #[arg(long)]
        publisher: String,

        /// The record key of the feed.
        #[arg(long, default_value = "atlas")]
        feed_rkey: String,

        #[arg(long, default_value = "127.0.0.1:3000")]
        listen: SocketAddr,

        /// Allow anyone to see the feed of any account by adding "&viewer=<DID>" to the URL. Can only
        /// be used when listening on a loopback address.
        #[arg(long)]
        dev: bool,

        /// How old a post can be before we stop recommending it, in hours.
        #[arg(long, default_value_t = 24.0)]
        window_hours: f64,

        /// How much of the feed is out-of-network, from 0 to 1.
        #[arg(long, default_value_t = 0.5)]
        out_of_network_share: f32,

        /// Delete the oldest feedback once it takes up more than this many GiB.
        #[arg(long)]
        max_feedback_gib: Option<f64>,

        #[arg(long, default_value = "https://plc.directory")]
        plc_directory: String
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
        Command::Ingest { stream, from } => {
            let start_cursor = from.map(|time| time.timestamp_micros() as u64);
            ingest::run(stream.into_options(start_cursor), |_| {}).await
        }

        Command::Serve {
            stream,
            model,
            text_model,
            image_model,
            hostname,
            publisher,
            feed_rkey,
            listen,
            dev,
            window_hours,
            out_of_network_share,
            max_feedback_gib,
            plc_directory
        } => {
            server::run(server::ServeOptions {
                ingest: stream.into_options(None),
                endpoints: atproto::AtprotoEndpoints {
                    relay: "https://bsky.network".to_string(),
                    plc_directory,
                    appview: "https://public.api.bsky.app".to_string()
                },
                model_directory: model,
                text_model_directory: text_model,
                image_model_directory: image_model,
                hostname,
                publisher_did: publisher,
                feed_rkey,
                listen,
                dev,
                window: Duration::from_secs_f64(window_hours * 3600.0),
                out_of_network_share,
                max_feedback_bytes: max_feedback_gib.map(gibibytes_to_bytes)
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

fn gibibytes_to_bytes(gibibytes: f64) -> u64 {
    (gibibytes * BYTES_PER_GIBIBYTE) as u64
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
