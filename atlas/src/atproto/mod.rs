use std::collections::HashMap;
use std::fmt;
use std::time::Duration;

use anyhow::{anyhow, bail, Context};
use chrono::{DateTime, Utc};
use futures::TryStreamExt;
use reqwest::header::{ACCEPT_ENCODING, USER_AGENT};
use serde_json::Value;

use crate::util;

pub mod ipld;
pub mod mst;
pub mod repo;

/// The collection (NSID) that all posts live in.
pub const POST_COLLECTION: &str = "app.bsky.feed.post";

/// The collection (NSID) that all likes live in.
const LIKE_COLLECTION: &str = "app.bsky.feed.like";

/// The most records `com.atproto.repo.listRecords` can return at once.
const MAX_LISTED_RECORDS: usize = 100;

/// How long we wait for a DID document before giving up.
const DID_DOCUMENT_TIMEOUT: Duration = Duration::from_secs(10);

/// How long we wait for a single page of records before giving up.
const LIST_RECORDS_TIMEOUT: Duration = Duration::from_secs(20);

/// How long we wait for the AppView to return posts before giving up.
const GET_POSTS_TIMEOUT: Duration = Duration::from_secs(20);

/// How long we wait for an image before giving up.
const IMAGE_TIMEOUT: Duration = Duration::from_secs(10);

/// How long we wait for a full repository download before giving up.
/// Some repositories take up tens of megabytes, and some PDSes are quite slow.
const REPO_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(4 * 60);

/// Represents an AT URI that points to a single record, e.g.
/// `at://did:plc:xggvpr6dqlxdit3gjqg3wn6t/app.bsky.feed.post/3keq6wv2c4v2x`.
#[derive(Debug, Hash, Eq, PartialEq, Clone)]
pub struct AtUri {
    /// The owner of the record. Usually a DID, but do note that handles are also valid here.
    pub authority: String,
    pub collection: String,
    pub rkey: String
}

impl AtUri {
    /// Parses an AT URI that points to a record. Returns `None` if the URI is malformed, or
    /// if it points to something else (e.g. a whole collection).
    pub fn parse(uri: &str) -> Option<AtUri> {
        let path = uri.trim().strip_prefix("at://")?;

        // Tolerate a single trailing slash
        let path = path.strip_suffix('/').unwrap_or(path);

        let mut segments = path.split('/');
        let authority = segments.next()?;
        let collection = segments.next()?;
        let rkey = segments.next()?;

        let any_segment_empty = authority.is_empty() || collection.is_empty() || rkey.is_empty();
        if any_segment_empty || segments.next().is_some() {
            return None;
        }

        Some(AtUri {
            authority: authority.to_string(),
            collection: collection.to_string(),
            rkey: rkey.to_string()
        })
    }
}

impl fmt::Display for AtUri {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "at://{}/{}/{}", self.authority, self.collection, self.rkey)
    }
}

/// Returns `false` for IP addresses, ports, and names that only exist on the local network.
fn is_public_domain(domain: &str) -> bool {
    let has_valid_characters = domain.chars().all(|char| char.is_ascii_alphanumeric() || char == '-' || char == '.');
    let Some((_, top_level_domain)) = domain.rsplit_once('.') else {
        return false;
    };

    has_valid_characters
        && top_level_domain.starts_with(|char: char| char.is_ascii_alphabetic())
        && !["local", "localhost", "internal"].contains(&top_level_domain.to_ascii_lowercase().as_str())
}

/// Represents a parsed CAR archive. The blocks are NOT decoded.
pub type Car = (Vec<(rs_car::Cid, Vec<u8>)>, rs_car::CarHeader);

#[derive(serde::Deserialize)]
struct ResolveHandleResponse {
    did: String
}

#[derive(serde::Deserialize)]
struct DidDocumentService {
    id: String,
    #[serde(rename = "serviceEndpoint")]
    endpoint: String
}

#[derive(serde::Deserialize)]
struct VerificationMethod {
    id: String,
    #[serde(rename = "publicKeyMultibase")]
    public_key: Option<String>
}

#[derive(serde::Deserialize)]
pub struct DidDocument {
    #[serde(default)]
    service: Vec<DidDocumentService>,

    #[serde(default, rename = "verificationMethod")]
    verification_methods: Vec<VerificationMethod>
}

impl DidDocument {
    /// Returns the URL of the PDS that hosts the repository of the account.
    pub fn pds(&self) -> Option<&str> {
        self.service
            .iter()
            .find(|service| service.id.ends_with("#atproto_pds"))
            .map(|service| service.endpoint.as_str())
    }

    /// Returns the public key that the account signs everything with.
    pub fn signing_key(&self) -> Option<&str> {
        self.verification_methods
            .iter()
            .find(|method| method.id.ends_with("#atproto"))
            .and_then(|method| method.public_key.as_deref())
    }
}

#[derive(serde::Deserialize)]
struct ListRecordsResponse {
    cursor: Option<String>,
    records: Vec<ListedRecord>
}

#[derive(serde::Deserialize)]
struct ListedRecord {
    value: Value
}

/// Represents a like of a post, as listed by a PDS.
pub struct ListedLike {
    pub post: AtUri,
    pub created_at: DateTime<Utc>
}

impl ListedLike {
    /// Returns `None` if the record is malformed, or if it's a like of something else (e.g. a feed).
    fn from_record(record: &ListedRecord) -> Option<ListedLike> {
        let subject = record.value.pointer("/subject/uri")?.as_str()?;
        let post = AtUri::parse(subject).filter(|uri| uri.collection == POST_COLLECTION)?;
        let created_at = DateTime::parse_from_rfc3339(record.value.get("createdAt")?.as_str()?).ok()?;

        Some(ListedLike { post, created_at: created_at.to_utc() })
    }
}

#[derive(serde::Deserialize)]
struct GetPostsResponse {
    posts: Vec<PostView>
}

#[derive(serde::Deserialize)]
struct PostView {
    uri: String,
    record: Value,
    embed: Option<Value>,

    #[serde(default, rename = "likeCount")]
    likes: u32,

    #[serde(default, rename = "replyCount")]
    replies: u32,

    #[serde(default, rename = "quoteCount")]
    quotes: u32
}

/// Represents the content of a post, as returned by the AppView.
pub struct PostDetails {
    /// The text of the post, along with the text of the post it quotes or the title of its link.
    pub text: String,

    /// The URL of a small version of the first image. For videos, this is the thumbnail.
    pub image_url: Option<String>,

    pub likes: u32,
    pub replies: u32,
    pub quotes: u32
}

impl PostView {
    fn full_text(&self) -> String {
        let text = self.record["text"].as_str().unwrap_or_default();

        let embedded_text = self.embed.as_ref().and_then(|embed| {
            ["/record/value/text", "/record/record/value/text", "/external/title"]
                .iter()
                .find_map(|pointer| embed.pointer(pointer)?.as_str())
        });

        match embedded_text {
            Some(embedded_text) if !text.is_empty() => format!("{text} | {embedded_text}"),
            Some(embedded_text) => embedded_text.to_string(),
            None => text.to_string()
        }
    }
}

/// Returns the URL of the first image in an embed. If it doesn't have any, looks for one in the quoted post.
fn find_image(embed: &Value) -> Option<&str> {
    let media = embed.get("media").unwrap_or(embed);

    let own_image = ["/images/0/thumb", "/items/0/thumbnail", "/thumbnail", "/external/thumb"]
        .iter()
        .find_map(|pointer| media.pointer(pointer)?.as_str());

    own_image.or_else(|| {
        ["/record/embeds/0", "/record/record/embeds/0"]
            .iter()
            .find_map(|pointer| find_image(embed.pointer(pointer)?))
    })
}

/// Represents endpoints the `AtprotoClient` makes requests to.
pub struct AtprotoEndpoints {
    /// The relay to fall back to when we can't reach a PDS.
    pub relay: String,

    /// The directory to use when resolving `did:plc` DIDs.
    pub plc_directory: String,

    /// The AppView to use when resolving handles and downloading posts.
    pub appview: String
}

/// Represents an AT Protocol client, which can resolve identities and download repositories.
pub struct AtprotoClient {
    http: reqwest::Client,
    endpoints: AtprotoEndpoints
}

impl AtprotoClient {
    pub fn new(endpoints: AtprotoEndpoints) -> Self {
        let http = reqwest::Client::builder()
            .default_headers(util::http_headers(&[
                (USER_AGENT, util::USER_AGENT),
                (ACCEPT_ENCODING, "gzip;q=1.0, identity;q=0.5")
            ]))
            .build()
            .expect("The HTTP client configuration should always be valid.");

        Self { http, endpoints }
    }

    /// Resolves a handle (e.g. `ascpixi.dev`) to a DID.
    pub async fn resolve_handle(&self, handle: &str) -> anyhow::Result<String> {
        let url = format!("{}/xrpc/com.atproto.identity.resolveHandle", self.endpoints.appview);

        let response: ResolveHandleResponse = self.http
            .get(url)
            .query(&[("handle", handle)])
            .send().await?
            .error_for_status()?
            .json().await?;

        Ok(response.did)
    }

    /// Returns the content of each post, by its AT URI. If a post does not exist, it will not be present in the returned hashmap.
    pub async fn get_posts(&self, uris: &[String]) -> anyhow::Result<HashMap<String, PostDetails>> {
        let query: Vec<_> = uris.iter().map(|uri| ("uris", uri)).collect();

        let response: GetPostsResponse = self.http
            .get(format!("{}/xrpc/app.bsky.feed.getPosts", self.endpoints.appview))
            .query(&query)
            .timeout(GET_POSTS_TIMEOUT)
            .send().await?
            .error_for_status()?
            .json().await
            .context("The AppView returned malformed posts.")?;

        Ok(response.posts
            .into_iter()
            .map(|post| {
                let details = PostDetails {
                    text: post.full_text(),
                    image_url: post.embed.as_ref().and_then(find_image).map(str::to_string),
                    likes: post.likes,
                    replies: post.replies,
                    quotes: post.quotes
                };

                (post.uri, details)
            })
            .collect())
    }

    pub async fn download_image(&self, url: &str) -> anyhow::Result<Vec<u8>> {
        let response = self.http
            .get(url)
            .timeout(IMAGE_TIMEOUT)
            .send().await?
            .error_for_status()?;

        Ok(response.bytes().await?.to_vec())
    }

    /// Downloads the DID document of `did`.
    pub async fn resolve_did(&self, did: &str) -> anyhow::Result<DidDocument> {
        let document_url = if did.starts_with("did:plc:") {
            format!("{}/{did}", self.endpoints.plc_directory)
        } else if let Some(domain) = did.strip_prefix("did:web:") {
            if !is_public_domain(domain) {
                bail!("{did} does not point to a public domain.");
            }

            format!("https://{domain}/.well-known/did.json")
        } else {
            bail!("The DID method of {did} is not supported (only did:plc and did:web are).");
        };

        self.http
            .get(document_url)
            .timeout(DID_DOCUMENT_TIMEOUT)
            .send().await?
            .error_for_status()?
            .json().await
            .with_context(|| format!("The DID document of {did} is malformed."))
    }

    /// Resolves a DID to the URL of the PDS that hosts its repository.
    pub async fn resolve_pds(&self, did: &str) -> anyhow::Result<String> {
        self.resolve_did(did).await?
            .pds()
            .map(str::to_string)
            .ok_or_else(|| anyhow!("The DID document of {did} does not list a PDS."))
    }

    /// Returns up to `limit` of the newest likes of `did`.
    pub async fn list_recent_likes(&self, did: &str, limit: usize) -> anyhow::Result<Vec<ListedLike>> {
        let pds = self.resolve_pds(did).await?;
        let page_size = MAX_LISTED_RECORDS.to_string();

        let mut likes = Vec::new();
        let mut cursor: Option<String> = None;

        while likes.len() < limit {
            let mut query = vec![
                ("repo", did),
                ("collection", LIKE_COLLECTION),
                ("limit", &page_size)
            ];

            if let Some(cursor) = &cursor {
                query.push(("cursor", cursor));
            }

            let page: ListRecordsResponse = self.http
                .get(format!("{pds}/xrpc/com.atproto.repo.listRecords"))
                .query(&query)
                .timeout(LIST_RECORDS_TIMEOUT)
                .send().await?
                .error_for_status()?
                .json().await
                .with_context(|| format!("The PDS of {did} returned a malformed list of likes."))?;

            likes.extend(page.records.iter().filter_map(ListedLike::from_record));

            if page.cursor.is_none() || page.records.is_empty() {
                break;
            }

            cursor = page.cursor;
        }

        likes.truncate(limit);
        Ok(likes)
    }

    /// Downloads the full repository of `did` from the given PDS or relay.
    pub async fn get_repo(&self, did: &str, service: &str) -> anyhow::Result<Car> {
        let response = self.http
            .get(format!("{service}/xrpc/com.atproto.sync.getRepo"))
            .query(&[("did", did)])
            .timeout(REPO_DOWNLOAD_TIMEOUT)
            .send().await?
            .error_for_status()?;

        let mut stream = response
            .bytes_stream()
            .map_err(futures::io::Error::other)
            .into_async_read();

        let car = rs_car::car_read_all(&mut stream, true)
            .await
            .map_err(|err| anyhow!("The repository of {did} is not a valid CAR file: {err:?}"))?;

        Ok(car)
    }

    /// Downloads the full repository of `did` from its PDS. If that doesn't work, falls back to the relay.
    pub async fn download_repo(&self, did: &str) -> anyhow::Result<Car> {
        let pds_attempt = match self.resolve_pds(did).await {
            Ok(pds) => self.get_repo(did, &pds).await,
            Err(err) => Err(err)
        };

        match pds_attempt {
            Ok(car) => Ok(car),
            Err(pds_err) => {
                log::warn!("Could not download {did} from its PDS ({pds_err:#}), trying the relay instead.");
                self.get_repo(did, &self.endpoints.relay).await
            }
        }
    }
}
