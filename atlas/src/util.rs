use reqwest::header::{HeaderMap, HeaderName};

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
