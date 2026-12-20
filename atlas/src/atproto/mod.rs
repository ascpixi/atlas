use std::{collections::HashMap, sync::Mutex, time::Duration};
use std::time::SystemTime;
use lazy_static::lazy_static;
use futures::{StreamExt, TryStreamExt};
use reqwest::{header::{ACCEPT_ENCODING, USER_AGENT}, Url};

use crate::util;

pub mod ipld;
pub mod mst;

#[derive(Hash, Eq, PartialEq, Clone)]
pub struct NormalizedAtUri {
    pub did: String,
    pub collection: String,
    pub rkey: String
}

/// Parses an AT URI that points to a record.
pub async fn parse_at_uri(mut uri: &str, atp: &AtprotoClient) -> Option<NormalizedAtUri> {
    uri = uri.trim();

    macro_rules! report_err {
        ($err: expr) => {
            if uri.len() > 90 {
                let abbr = &uri[..90];
                println!("warn: {}: {}...", $err, abbr);
            } else {
                println!("warn: {}: {}", $err, uri);
            }

            return None;
        }
    }

    if !uri.starts_with("at://") {
        report_err!("missing AT URI prefix");
    }

    // Tolerate a single trailing slash
    let parts = if uri.ends_with("/") { &uri[5..(uri.len() - 1)] } else { &uri[5..] };
    let tokens: Vec<&str> = parts.split("/").collect();

    if tokens.len() != 3 {
        let l = tokens.len();
        report_err!(format!("encountered {l} tokens instead of 3 in AT URI"));
    }

    let mut resolved_did: Option<String> = None;
    if !tokens[0].starts_with("did:") {
        // AUTHORITY is not a DID; we need to transform the domain to one
        let handle = tokens[0];
        let resp = atp.resolve_handle(handle).await;

        if let Ok(resp) = resp {
            resolved_did = Some(resp.did);
        } else {
            println!("warn: could not resolve handle {handle} for an AT URI");
            report_err!("couldn't resolve handle for AT URI");
        }
    }

    return Some(NormalizedAtUri {
        did: if let Some(x) = resolved_did { x } else { tokens[0][4..].to_string() },
        collection: tokens[1].to_string(),
        rkey: tokens[2].to_string()
    });
}

/// Represents a parsed CAR archive, with all blocks being parsed as IPLDs. If a block
/// is not a valid IPLD, it will not be included in the vector.
pub type Car = (Vec<(rs_car::Cid, Vec<u8>)>, rs_car::CarHeader);

#[derive(Debug, serde::Deserialize)]
pub struct Repo {
    pub did: String,
    pub head: String,
    pub rev: String,
    pub active: Option<bool>,
    #[serde(default)] pub status: Option<String>
}

/// Represents a response from the `com.atproto.sync.getRepo` XRPC endpoint.
#[derive(Debug, serde::Deserialize)]
pub struct ListReposResponse {
    pub cursor: Option<String>,
    pub repos: Vec<Repo>
}

/// Represents a response from the `com.atproto.identity.resolveHandle` XRPC endpoint.
#[derive(Debug, serde::Deserialize)]
pub struct ResolveHandleResponse {
    pub did: String
}

/// Represents a repo that was retrieved via the `com.atproto.sync.getRepo` endpoint.
pub struct RetrievedRepo {
    pub raw_length: u64,
    pub car: Car
}

/// Represents the state of the AT Protocol client, which can retrieve data from
/// specific PDSes or a relay.
pub struct AtprotoClient {
    /// The HTTP client to use when performing requests.
    client: reqwest::Client,

    /// The URL of the relay, used when no specific PDS is specified.
    relay_url: String
}

/// Represents an error which may occur when retrieving a repository from a PDS or a relay.
#[derive(Debug)]
pub enum RepoError {
    Request(reqwest::Error),
    Decode(rs_car::CarDecodeError)
}

impl From<reqwest::Error> for RepoError {
    fn from(err: reqwest::Error) -> Self { RepoError::Request(err)}
}

impl From<rs_car::CarDecodeError> for RepoError {
    fn from(err: rs_car::CarDecodeError) -> Self { RepoError::Decode(err) }
}

impl AtprotoClient {
    pub fn new(relay_url: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::builder()
                .default_headers(
                    util::http_headers(&[
                        (USER_AGENT, "Mozilla/5.0 (compatible; AtlasBackfiller/0.0.1; +https://atlas.ascpixi.dev)"),
                        (ACCEPT_ENCODING, "gzip;q=1.0, identity;q=0.5")
                    ])
                )
                .build()
                .unwrap(),

            relay_url: relay_url.into()
        }
    }

    /// Lists all repos known by the relay.
    pub async fn list_repos(
        &self,
        limit: Option<i32>,
        cursor: Option<&str>
    ) -> Result<ListReposResponse, reqwest::Error> {
        let root = &self.relay_url;

        let mut params = Vec::new();
        if let Some(limit) = limit {
            params.push(("limit", limit.to_string()))
        }

        if let Some(cursor) = cursor {
            params.push(("cursor", cursor.to_string()))
        }

        self.client
            .get(format!("{root}/xrpc/com.atproto.sync.listRepos"))
            .query(&params)
            .send().await?
            .json::<ListReposResponse>()
            .await
    }

    /// Gets the parsed CAR data of a repo from the given PDS. If None is specified
    /// for `service`, the relay is used instead.
    pub async fn get_repo(
        &self,
        did: &str,
        service: Option<&str>
    ) -> Result<RetrievedRepo, RepoError> {
        let root = service.unwrap_or(&self.relay_url);

        let resp = self.client
            .get(format!("{root}/xrpc/com.atproto.sync.getRepo"))
            .query(&[("did", did)])
            .timeout(Duration::from_secs(4 * 60))
            .send().await?;

        let mut downloaded = 0u64;
        let mut stream = resp
            .bytes_stream()
            .map(|chunk| {
                if let Ok(chunk) = &chunk {
                    downloaded += chunk.len() as u64;
                }

                chunk
            })
            .map_err(futures::io::Error::other)
            .into_async_read();

        let car = rs_car::car_read_all(&mut stream, true).await;

        if let Err(err) = car {
            Err(err.into())
        } else {
            Ok(RetrievedRepo {
                car: car.unwrap(),
                raw_length: downloaded
            })
        }
    }

    /// Resolves a handle (domain name) to a DID.
    pub async fn resolve_handle(
        &self,
        handle: &str
     ) -> Result<ResolveHandleResponse, reqwest::Error> {
        let root = &self.relay_url;

        self.client
            .get(format!("{root}/xrpc/com.atproto.identity.resolveHandle"))
            .query(&[
                ("handle", handle)
            ])
            .send().await?
            .json::<ResolveHandleResponse>()
            .await
    }
}

lazy_static! {
    /// Maps PDS'es on cooldown to the time their cooldown period ends, as well as the
    /// actual cooldown amount.
    static ref PDS_COOLDOWN: Mutex<
        HashMap<String, (SystemTime, Duration)>
    > = Mutex::new(HashMap::new());
}

/// Attempts to get repository data from a PDS, managing cooldowns.
async fn try_get_repo_from_pds<'a>(
    atp: &AtprotoClient,
    pds: Option<&str>,
    did: &str
) -> Option<Car> {
    if pds.is_none() {
        return None;
    }

    let pds = pds.unwrap();

    let mut prev_cooldown: Option<Duration> = None;

    {
        let mut pds_cooldown = PDS_COOLDOWN.lock().unwrap();

        if pds_cooldown.contains_key(pds) {
            let (expires, duration) = *pds_cooldown.get(pds).unwrap();
            if expires > SystemTime::now() {
                return None; // PDS is on cooldown
            }

            println!("info: cooldown for PDS {pds} expired");
            prev_cooldown = Some(duration);
            pds_cooldown.remove(pds);
        }
    }

    let started_at = SystemTime::now();
    let fetch_result = atp.get_repo(did, Some(pds)).await;
    let took_secs = SystemTime::now()
        .duration_since(started_at)
        .unwrap()
        .as_secs_f32();

    if fetch_result.is_err() {
        println!("warn: request to PDS {pds} failed for {did}, trying the relay");
        return None;
    }

    let repo = fetch_result.unwrap();

    if took_secs > 3.0 {
        // If we're reaching speeds < 1 mb/s, and the download took more than 3s,
        // that means that something is probably going on with that PDS. If that's
        // the case, we put it on hold for 5 minutes (or double the previous timeout amount)
        // before we start directly downloading from it again.
        let mbps = repo.raw_length as f32 / (1024.0 * 1024.0) / took_secs;
        
        if mbps < 1.0 {
            let cooldown_time = if let Some(c) = prev_cooldown {
                c * 2
            } else {
                Duration::from_secs(5 * 60)
            };

            let cooldown_time_s = cooldown_time.as_secs_f32();

            println!("warn: PDS {pds} took {took_secs:.2}s with {mbps:.2} MiB/s - putting it on timeout for {cooldown_time_s:.2}s");
            PDS_COOLDOWN.lock().unwrap().insert(
                pds.into(), 
                (SystemTime::now() + cooldown_time, cooldown_time)
            );
        }
    }

    return Some(repo.car);
}

/// Gets the data for the given repository, trying to request data from the PDS
/// first if it has been specified. Also applies cooldowns to malfunctioning PDS'es,
/// and re-routes traffic to the relay as a fallback.
pub async fn get_repo_data(
    atp: &AtprotoClient,
    did: &str, pds: Option<&str>
) -> Result<Car, RepoError> {
    if let Some(car) = try_get_repo_from_pds(atp, pds, did).await {
        return Ok(car);
    } else {
        return match atp.get_repo(did, None).await {
            Ok(resp) => Ok(resp.car),
            Err(err) => Err(err)
        };
    }
}

/// Removes the 'did:' prefix from the given string.
pub fn shorten_did(did: &str) -> &str {
    if did.starts_with("did:") { &did[4..] } else { did }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PartialPlcService {
    service_endpoint: String,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct PartialPlcResponse {
    service: Vec<PartialPlcService>,
}

/// Gets the PDS for a DID PLC. If the given DID is not a DID PLC (i.e. prefixed with
/// "did:plc"), this function will throw an error;
pub async fn pds_for_did_plc(did: &str, plc_dir_url: &str) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if !did.starts_with("did:plc:") {
        return Err(format!("Given DID {did} is not a valid DID PLC").into());
    }

    let url = Url::parse(plc_dir_url)?.join(&format!("/{did}"))?;
    let response = reqwest::get(url).await?;

    if response.status() != reqwest::StatusCode::OK {
        return Ok(None);
    }

    let data: PartialPlcResponse = match response.json().await {
        Ok(data) => data,
        Err(_) => {
            eprintln!("warn: DID PLC response for {did} returned HTTP 200, but the schema is invalid");
            return Ok(None);
        }
    };

    Ok(data.service.first().map(|s| s.service_endpoint.clone()))
}
