use std::io;
use std::thread::Scope;
use std::thread::ScopedJoinHandle;

use reqwest::header::HeaderName;
use reqwest::header::HeaderMap;

/// Creates a `HeaderMap` from the given key-value pair collection.
pub fn http_headers(items: &[(HeaderName, &str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();

    for header in items {
        headers.insert(header.0.clone(), header.1.parse().unwrap());
    }

    return headers;
}

/// Spawns a thread, with the given name, placing it in the given scope.
pub fn spawn_thread<'scope, 'env, F, T>(
    name: String,
    scope: &'scope Scope<'scope, 'env>,
    f: F,
) -> io::Result<ScopedJoinHandle<'scope, T>>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope
{
    std::thread::Builder::new()
        .name(name)
        .spawn_scoped(scope, f)
}

/// Creates `log_info!`, `log_warn!`, and `log_error!` shorthands that specify the
/// target as the second parameter.
/// 
/// Usage:
/// 
///     create_logging_shorthands!(($) "example_target")
///
// This macro uses a workaround to define macros with an indefinite amount of
// arguments as described by https://stackoverflow.com/a/75339614/13153269
#[macro_export]
macro_rules! create_logging_shorthands {
    (($dollar:tt) $target:expr) => {
        #[allow(unused_macros)]
        macro_rules! log_info {
            ($dollar($arg:tt)*) => {
                log::info!(target: $target, $dollar($arg)*);
            };
        }

        #[allow(unused_macros)]
        macro_rules! log_error {
            ($dollar($arg:tt)*) => {
                log::error!(target: $target, $dollar($arg)*);
            };
        }

        #[allow(unused_macros)]
        macro_rules! log_warn {
            ($dollar($arg:tt)*) => {
                log::warn!(target: $target, $dollar($arg)*);
            };
        }
    };
}

/// If the given expression does not match `Some(v)`, the macro will continue the
/// loop it is used in to skip iterating the current element via `continue`. Otherwise,
/// results in the unwrapped value.
#[macro_export]
macro_rules! continue_if_none {
    ($x: expr) => {
        match $x {
            Some(v) => v,
            _ => continue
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

/// Allows for easier iteration of two different collections (which have `.iter()` methods).
#[macro_export]
macro_rules! iter_two {
    ($one:expr, $two:expr) => {
        $one.iter().zip($two.iter())
    };
}
