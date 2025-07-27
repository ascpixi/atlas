use std::path::PathBuf;

use chrono::Local;
use clap::{Arg, Command};
use database::DatabaseCache;
use log::LevelFilter;

pub mod atproto;
pub mod database;
pub mod util;

mod live;
mod backfill;

create_logging_shorthands!(($) "main");

#[tokio::main]
async fn main() {
    let cli = Command::new("atlas-sync")
        .version("0.0.1")
        .arg(
            Arg::new("relay")
                .short('r')
                .long("relay")
                .default_value("https://bsky.network")
                .help("The URL of the relay to use.")
        )
        .arg(
            Arg::new("plc-dir")
                .short('p')
                .long("plc-dir")
                .default_value("https://plc.directory")
                .help("The directory to use when resolving DID PLCs.")
        )
        .arg(
            Arg::new("db")
                .short('d')
                .long("db")
                .help("A connection string for the target PostgreSQL database. If not specified, will use ATLAS_DB_URL")
        )
        .arg(
            Arg::new("log")
                .short('l')
                .long("log")
                .default_value("./logs")
                .help("The directory to store logs in.")
        )
        .arg(
            Arg::new("bf-workers")
                .short('w')
                .long("bf-workers")
                .default_value("16")
                .value_parser(clap::value_parser!(i32))
                .help("The number of parallel workers to use when backfilling. Workers are always I/O bound.")
        );

    let matches = cli.get_matches();

    let relay_url = matches.get_one::<String>("relay").unwrap();
    let plc_dir = matches.get_one::<String>("plc-dir").unwrap();
    let bf_workers = *matches.get_one::<i32>("bf-workers").unwrap();
    let log_dir = matches.get_one::<String>("log").unwrap();

    std::fs::create_dir_all(log_dir).expect("Could not create log directory");
    
    // If there is a `latest.log` file already, rotate it via its creation timestamp
    let logfile_path = PathBuf::from_iter([log_dir, "latest.log"]);
    if let Ok(metadata) = std::fs::metadata(&logfile_path) {
        if !metadata.is_file() {
            eprintln!("error: latest log file is a directory - please delete it manually if possible");
            std::process::exit(1);
        }

        let timestamp = Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
        std::fs::rename(&logfile_path, format!("logs/{timestamp}.log"))
            .expect("Could not rename previous logfile");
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
        .chain(fern::log_file(logfile_path).unwrap())
        .chain(std::io::stdout())
        .apply()
        .expect("Could not setup fern logging");

    let db_url = match matches.get_one::<String>("db") {
        Some(url) => url.to_string(),
        None => match std::env::var("ATLAS_DB_URL") {
            Ok(url) => url,
            Err(_) => {
                log_error!("no database provided (try setting the ATLAS_DB_URL environment variable or providing the '--db' parameter)");
                std::process::exit(1);
            }
        },
    };

    let mut cfg = deadpool_postgres::Config::new();
    cfg.url = Some(db_url.to_string());
    cfg.pool = Some(deadpool_postgres::PoolConfig {
        max_size: bf_workers as usize + 1,
        ..Default::default()
    });

    let db_cache = DatabaseCache::new();
    let pool = cfg.create_pool(
        Some(deadpool_postgres::Runtime::Tokio1),
        tokio_postgres::NoTls
    ).expect("failed to create pool");

    log_info!("{n} PostgreSQL connections established", n = bf_workers + 1);

    let runtime = tokio::runtime::Handle::current();

    std::thread::scope(|scope| {
        // We launch two of the main sub-service threads here - the live synchronizer,
        // and the backfiller. The backfiller will exit once it is done backfilling,
        // and the live synchronizer will run until manually terminated.

        util::spawn_thread("backfill-main".to_string(), scope, || {
            runtime.block_on(async {
                backfill::perform_backfill(
                    relay_url,
                    plc_dir,
                    bf_workers,
                    &pool,
                    &db_cache
                ).await;
            });
        }).expect("Failed to spawn main backfill thread");

        util::spawn_thread("live-main".to_string(), scope, || {
            runtime.block_on(async {
                live::perform_live_sync(

                ).await;
            });
        }).expect("Failed to spawn main live synchronizer thread");
    });
}

