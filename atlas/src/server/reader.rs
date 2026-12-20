use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use futures::future::join_all;

use crate::atproto::PostDetails;
use crate::content::image::ImageVector;
use crate::content::PostContent;
use crate::model::rank::{self, RankOptions};
use crate::model::rerank::contention;
use crate::util;

use super::state::AppState;

/// How often to look for new posts to read.
const READ_INTERVAL: Duration = Duration::from_secs(5 * 60);

/// How many posts to read for each subscriber. This is more than what fits in a feed, since the
/// posts they see are replaced by other ones.
const READ_AHEAD: usize = 500;

/// We stop reading posts for subscribers who haven't used the feed for this long.
const ACTIVE_US: u64 = 24 * 3_600_000_000;

/// The most posts `app.bsky.feed.getPosts` can return at once.
const POSTS_PER_REQUEST: usize = 25;

impl AppState {
    /// Reads, ahead-of-time, the posts that subscribers might see next.
    pub async fn read_ahead(self: Arc<Self>) {
        loop {
            for did in self.active_subscribers() {
                if let Err(err) = self.read_posts_for(&did).await {
                    log::warn!("Could not read posts for {did}: {err:#}");
                }
            }

            // New subscribers don't have to wait for the next round.
            let _ = tokio::time::timeout(READ_INTERVAL, self.subscriber_added.notified()).await;
        }
    }

    /// Returns the DIDs of everyone who used the feed recently, starting with whoever used it last.
    fn active_subscribers(&self) -> Vec<String> {
        let cutoff_us = util::now_us().saturating_sub(ACTIVE_US);

        let mut active: Vec<_> = self.subscribers
            .lock()
            .iter()
            .filter(|(_, subscriber)| subscriber.last_request_us >= cutoff_us)
            .map(|(did, subscriber)| (subscriber.last_request_us, did.clone()))
            .collect();

        active.sort_by(|a, b| b.cmp(a));
        active.into_iter().map(|(_, did)| did).collect()
    }

    async fn read_posts_for(self: &Arc<Self>, did: &str) -> anyhow::Result<()> {
        let state = self.clone();
        let subscriber_did = did.to_string();
        let unread = tokio::task::spawn_blocking(move || state.unread_posts(&subscriber_did)).await?;

        for uris in unread.chunks(POSTS_PER_REQUEST) {
            let posts = self.client.get_posts(uris).await?;
            let images = self.download_images(&posts).await;
            let state = self.clone();
            let uris = uris.to_vec();

            tokio::task::spawn_blocking(move || {
                for uri in uris {
                    // Deleted posts are missing from the response.
                    let content = match posts.get(&uri) {
                        Some(post) => PostContent {
                            text: state.text_model.embed(&post.text)?,
                            image: images.get(&uri).and_then(|image| state.embed_image(image)),
                            contention: Some(contention(post.likes, post.replies, post.quotes))
                        },

                        None => PostContent::default()
                    };

                    state.content.write().insert(uri, content, util::now_us());
                }

                anyhow::Ok(())
            }).await??;
        }

        if !unread.is_empty() {
            log::info!("Read {} posts for {did}.", unread.len());
        }

        Ok(())
    }

    /// Returns the image of each post that has one, by its AT URI.
    async fn download_images(&self, posts: &HashMap<String, PostDetails>) -> HashMap<String, Vec<u8>> {
        let downloads = posts
            .iter()
            .filter_map(|(uri, post)| Some((uri, post.image_url.as_ref()?)))
            .map(|(uri, url)| async move {
                match self.client.download_image(url).await {
                    Ok(image) => Some((uri.clone(), image)),
                    Err(err) => {
                        log::warn!("Could not download an image of {uri}: {err:#}");
                        None
                    }
                }
            });

        join_all(downloads).await.into_iter().flatten().collect()
    }

    fn embed_image(&self, image: &[u8]) -> Option<Box<ImageVector>> {
        self.image_model
            .embed(image)
            .inspect_err(|err| log::warn!("Could not read an image: {err:#}"))
            .ok()
    }

    /// Returns the posts we should read for the given subscriber.
    fn unread_posts(&self, did: &str) -> Vec<String> {
        let Some(subscriber) = self.subscribers.lock().get(did).cloned() else {
            return Vec::new();
        };

        let candidates: Vec<_> = {
            let model = self.model.read();
            let viewer = subscriber.viewer(&model, model.now_us());
            let options = RankOptions { length: READ_AHEAD, ..self.rank };

            rank::rank(&model, &viewer, &options)
                .into_iter()
                .map(|pick| model.post_uri(pick.post))
                .collect()
        };

        let posts = subscriber.recent_likes
            .into_iter()
            .chain(subscriber.recent_less)
            .chain(candidates)
            .collect();
        self.content.write().filter_unread(posts, util::now_us())
    }
}
