use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::Context;
use reqwest::header::{HeaderMap, HeaderName};
use serde::de::DeserializeOwned;

/// The user agent Atlas identifies itself with.
pub const USER_AGENT: &str = "Mozilla/5.0 (compatible; Atlas/0.1; +https://atlas.ascpixi.dev)";

/// Creates a `HeaderMap` from the given key-value pair collection.
pub fn http_headers(items: &[(HeaderName, &str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();

    for (name, value) in items {
        headers.insert(name.clone(), value.parse().unwrap());
    }

    headers
}

/// Returns the current time, as a Unix timestamp in microseconds.
pub fn now_us() -> u64 {
    chrono::Utc::now().timestamp_micros() as u64
}

/// Returns a random ID, e.g. `9f86d081884c7d65`. Do NOT use this for anything security-related.
pub fn random_id() -> String {
    use std::hash::{BuildHasher, RandomState};

    // Each `RandomState` has different random keys, so even hashing nothing results in a random number.
    format!("{:016x}", RandomState::new().hash_one(()))
}

/// Compresses the given JSON and saves it.
pub fn save_compressed(path: &Path, json: &[u8]) -> anyhow::Result<()> {
    let temporary_path = path.with_extension("tmp");
    std::fs::write(&temporary_path, zstd::encode_all(json, zstd::DEFAULT_COMPRESSION_LEVEL)?)?;
    std::fs::rename(&temporary_path, path)?;

    Ok(())
}

/// Loads a file saved by `save_compressed`. If it doesn't exist, returns the default value.
pub fn load_compressed<T: DeserializeOwned + Default>(path: &Path) -> anyhow::Result<T> {
    if !path.exists() {
        return Ok(T::default());
    }

    let file = File::open(path).with_context(|| format!("Could not open {}.", path.display()))?;
    let reader = BufReader::new(zstd::Decoder::new(file)?);

    serde_json::from_reader(reader).with_context(|| format!("{} is corrupted.", path.display()))
}

/// Completes when the process is asked to stop (Ctrl-C or Ctrl-Break)
pub async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};

        let mut terminate = signal(SignalKind::terminate())
            .expect("Registering a SIGTERM handler should never fail.");

        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = terminate.recv() => {}
        }
    }

    #[cfg(windows)]
    {
        let mut ctrl_break = tokio::signal::windows::ctrl_break()
            .expect("Registering a Ctrl-Break handler should never fail.");

        tokio::select! {
            _ = tokio::signal::ctrl_c() => {},
            _ = ctrl_break.recv() => {}
        }
    }
}

/// If the given expression matches `Ok(v)`, the macro will result in `$wrap(v)`, where
/// `$wrap` is the given wrapper function (e.g. `|x| Some(x)`). Otherwise, results in an
/// `Err($err_msg)`.
#[macro_export]
macro_rules! maybe {
    ($expr:expr, $wrap:expr, $err_msg:expr) => {
        match $expr {
            Ok(val) => $wrap(val),
            Err(_) => Err($err_msg),
        }
    };
}
