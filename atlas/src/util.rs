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
