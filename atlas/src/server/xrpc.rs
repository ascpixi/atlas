use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::feedback::{Record, ServedItem};
use crate::model::subscribers::Interaction;
use crate::util;

use super::state::{AppState, Session};

// These are defined by the lexicon of `app.bsky.feed.getFeedSkeleton`.
const DEFAULT_PAGE_SIZE: usize = 50;
const MAX_PAGE_SIZE: usize = 100;

const GET_FEED_SKELETON: &str = "app.bsky.feed.getFeedSkeleton";
const SEND_INTERACTIONS: &str = "app.bsky.feed.sendInteractions";

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get("This is Atlas, a personalized Bluesky feed!"))
        .route("/.well-known/did.json", get(did_document))
        .route("/xrpc/app.bsky.feed.describeFeedGenerator", get(describe_feed_generator))
        .route(&format!("/xrpc/{GET_FEED_SKELETON}"), get(get_feed_skeleton))
        .route(&format!("/xrpc/{SEND_INTERACTIONS}"), post(send_interactions))
        .with_state(state)
}

struct XrpcError {
    status: StatusCode,
    name: &'static str,
    message: String
}

impl XrpcError {
    fn authentication_required(message: String) -> XrpcError {
        XrpcError { status: StatusCode::UNAUTHORIZED, name: "AuthenticationRequired", message }
    }
}

impl IntoResponse for XrpcError {
    fn into_response(self) -> Response {
        let body = json!({ "error": self.name, "message": self.message });
        (self.status, Json(body)).into_response()
    }
}

impl AppState {
    fn service_did(&self) -> String {
        format!("did:web:{}", self.hostname)
    }

    /// Returns the DID of the viewer, or `None` if they're logged out.
    async fn identify(
        &self,
        headers: &HeaderMap,
        dev_viewer: Option<String>,
        method: &str
    ) -> Result<Option<String>, XrpcError> {
        let Some(authorization) = headers.get(AUTHORIZATION) else {
            return Ok(dev_viewer.filter(|_| self.dev));
        };

        let token = authorization
            .to_str()
            .ok()
            .and_then(|value| value.strip_prefix("Bearer "))
            .ok_or_else(|| XrpcError::authentication_required("A bearer token is required.".to_string()))?;

        self.verifier
            .verify(&self.client, token, &self.service_did(), method)
            .await
            .map(Some)
            .map_err(|err| XrpcError::authentication_required(format!("{err:#}")))
    }
}

async fn did_document(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "@context": ["https://www.w3.org/ns/did/v1"],
        "id": state.service_did(),
        "service": [{
            "id": "#bsky_fg",
            "type": "BskyFeedGenerator",
            "serviceEndpoint": format!("https://{}", state.hostname)
        }]
    }))
}

async fn describe_feed_generator(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "did": state.service_did(),
        "feeds": [{ "uri": state.feed_uri }]
    }))
}

#[derive(Deserialize)]
struct FeedParams {
    feed: String,
    limit: Option<usize>,
    cursor: Option<String>,

    /// Who the feed is for. Only used with `--dev`.
    viewer: Option<String>
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FeedSkeleton {
    #[serde(skip_serializing_if = "Option::is_none")]
    cursor: Option<String>,
    feed: Vec<SkeletonItem>,

    /// Clients send this back to us with each interaction.
    req_id: String
}

#[derive(Serialize)]
struct SkeletonItem {
    post: String
}

/// Parses a cursor, e.g. `9f86d081884c7d65:50`. The first part is the ID of the session, and the second
/// one is how many posts to skip.
fn parse_cursor(cursor: &str) -> Option<(&str, usize)> {
    let (session_id, offset) = cursor.split_once(':')?;
    Some((session_id, offset.parse().ok()?))
}

async fn get_feed_skeleton(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(params): Query<FeedParams>
) -> Result<Json<FeedSkeleton>, XrpcError> {
    if params.feed != state.feed_uri {
        return Err(XrpcError {
            status: StatusCode::BAD_REQUEST,
            name: "UnknownFeed",
            message: format!("This server only has the feed {}.", state.feed_uri)
        });
    }

    let viewer = state.identify(&headers, params.viewer, GET_FEED_SKELETON).await?;
    if let Some(did) = &viewer {
        state.ensure_subscriber(did).await;
    }

    let limit = params.limit.unwrap_or(DEFAULT_PAGE_SIZE).clamp(1, MAX_PAGE_SIZE);

    // While a feed is open, the Bluesky app requests a single post every now and then to check for new
    // ones. The viewer never sees it, and they might still be scrolling through their current feed.
    let is_poll = limit == 1 && params.cursor.is_none();

    let can_reuse = |session: &Session| is_poll || (viewer.is_none() && session.is_fresh());
    let resumed = match (state.current_session(viewer.as_deref()), &params.cursor) {
        (Some(session), Some(cursor)) => parse_cursor(cursor)
            .filter(|(session_id, _)| *session_id == session.id)
            .map(|(_, offset)| (session.clone(), offset)),

        (Some(session), None) if can_reuse(&session) => Some((session, 0)),
        _ => None
    };

    let (session, offset) = match resumed {
        Some(resumed) => resumed,
        None => {
            let session = state.create_session(viewer.as_deref()).await.map_err(|err| XrpcError {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                name: "InternalServerError",
                message: format!("Could not create the feed: {err}")
            })?;

            (session, 0)
        }
    };

    let start = offset.min(session.items.len());
    let end = (start + limit).min(session.items.len());
    let page = &session.items[start..end];
    let request_id = util::random_id();

    if !is_poll {
        let now_us = util::now_us();

        // Not all clients tell us which posts were seen. If someone requests the next page, we assume
        // that they've seen all of the previous ones.
        if let Some(did) = &viewer {
            for item in &session.items[..start] {
                state.record_interaction(did, Interaction::Seen, &item.post, now_us);
            }
        }

        state.feedback.write(Record::Served {
            time_us: now_us,
            viewer,
            request_id: request_id.clone(),
            offset: start,
            items: page
                .iter()
                .map(|item| ServedItem { post: item.post.clone(), source: item.source, score: item.score })
                .collect()
        });
    }

    Ok(Json(FeedSkeleton {
        cursor: (end < session.items.len()).then(|| format!("{}:{end}", session.id)),
        feed: page.iter().map(|item| SkeletonItem { post: item.post.clone() }).collect(),
        req_id: request_id
    }))
}

#[derive(Deserialize)]
struct InteractionsParams {
    /// Who sent the interactions. Only used with `--dev`.
    viewer: Option<String>
}

#[derive(Deserialize)]
struct InteractionsInput {
    interactions: Vec<InteractionInput>
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct InteractionInput {
    item: Option<String>,
    event: Option<String>,
    req_id: Option<String>
}

async fn send_interactions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(params): Query<InteractionsParams>,
    Json(input): Json<InteractionsInput>
) -> Result<Json<Value>, XrpcError> {
    let viewer = state
        .identify(&headers, params.viewer, SEND_INTERACTIONS)
        .await?
        .ok_or_else(|| XrpcError::authentication_required("You need to be logged in to send interactions.".to_string()))?;

    let now_us = util::now_us();

    for input in input.interactions {
        let (Some(post), Some(event)) = (input.item, input.event) else {
            continue;
        };

        if let Some(interaction) = Interaction::parse(&event) {
            state.record_interaction(&viewer, interaction, &post, now_us);
        }

        state.feedback.write(Record::Interaction {
            time_us: now_us,
            viewer: viewer.clone(),
            post,
            event,
            request_id: input.req_id
        });
    }

    Ok(Json(json!({})))
}
