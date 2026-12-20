use std::path::PathBuf;

use chrono::Local;
use clap::{Arg, Command};
use log::LevelFilter;

pub mod atproto;
pub mod util;

mod live;

create_logging_shorthands!(($) "main");

#[tokio::main]
async fn main() {
    let cli = Command::new("atlas")
        .version("0.0.1")
        .arg(
            Arg::new("log")
                .short('l')
                .long("log")
                .default_value("./logs")
                .help("The directory to store logs in.")
        );

    let matches = cli.get_matches();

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

    live::perform_live_sync().await;
}
