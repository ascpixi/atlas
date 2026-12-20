use std::collections::{HashMap, VecDeque};

use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};

mod base64_vector;
pub mod image;
pub mod text;

use image::ImageVector;
use text::TextVector;

/// How many of the most similar likes we compare a post to.
const CLOSEST_LIKES: usize = 10;

/// How long to remember posts that nobody needs anymore.
const REMEMBER_UNUSED_US: u64 = 3_600_000_000;

/// Represents the content of a post. This is empty for posts that don't exist anymore.
#[derive(Default, Serialize, Deserialize)]
pub struct PostContent {
    /// This is `None` if the post has no meaningful text.
    #[serde(with = "base64_vector")]
    pub text: Option<Box<TextVector>>,

    #[serde(with = "base64_vector")]
    pub image: Option<Box<ImageVector>>,

    /// How much people argue about the post.
    pub contention: Option<f32>
}

#[derive(Serialize, Deserialize)]
struct ReadPost {
    content: PostContent,
    last_used_us: u64
}

/// Represents the content of all posts we've read, by their AT URI.
#[derive(Default, Serialize, Deserialize)]
pub struct ContentStore {
    posts: HashMap<String, ReadPost>
}

impl ContentStore {
    pub fn insert(&mut self, post: String, content: PostContent, now_us: u64) {
        self.posts.insert(post, ReadPost { content, last_used_us: now_us });
    }

    /// Returns the posts we haven't read yet. The rest are kept for longer.
    pub fn filter_unread(&mut self, posts: Vec<String>, now_us: u64) -> Vec<String> {
        posts
            .into_iter()
            .filter(|post| match self.posts.get_mut(post) {
                Some(read) => {
                    read.last_used_us = now_us;
                    false
                }

                None => true
            })
            .collect()
    }

    /// Forgets posts that haven't been used in a while.
    pub fn sweep(&mut self, now_us: u64) {
        self.posts.retain(|_, post| post.last_used_us + REMEMBER_UNUSED_US >= now_us);
    }

    pub fn len(&self) -> usize {
        self.posts.len()
    }

    /// Returns how similar each post is to the ones the viewer liked. Posts that haven't been read yet get a 0.
    pub fn similarities_to_likes(&self, posts: &[String], likes: &VecDeque<String>) -> Vec<f32> {
        self.similarities(posts, likes)
            .into_iter()
            .map(|similarities| mean_of_highest(similarities, CLOSEST_LIKES))
            .collect()
    }

    /// Returns how much people argue about the given post, or `None` if we haven't read it yet.
    pub fn contention(&self, post: &str) -> Option<f32> {
        self.posts.get(post)?.content.contention
    }

    /// Compares each post to all of `others`. Skips the ones out of `others` that we haven't read yet.
    pub fn similarities(&self, posts: &[String], others: &VecDeque<String>) -> Vec<Vec<f32>> {
        let contents: Vec<_> = posts.iter().map(|post| self.content(post)).collect();

        // All vectors are somewhat similar to each other. Subtracting the average one leaves us with what
        // makes each of them different.
        let average_text = average(contents.iter().flatten().filter_map(|content| content.text.as_deref()));
        let average_image = average(contents.iter().flatten().filter_map(|content| content.image.as_deref()));

        let directions = |content: &PostContent| Directions {
            text: content.text.as_deref().map(|text| direction(text, &average_text)),
            image: content.image.as_deref().map(|image| direction(image, &average_image))
        };

        let others: Vec<_> = others.iter().filter_map(|post| self.content(post)).map(directions).collect();

        contents
            .into_iter()
            .map(|content| {
                let post = content.map(directions).unwrap_or_default();
                others.iter().map(|other| post.similarity(other)).collect()
            })
            .collect()
    }

    fn content(&self, post: &str) -> Option<&PostContent> {
        self.posts.get(post).map(|post| &post.content)
    }
}

/// Represents what makes a post different from the average one.
#[derive(Default)]
struct Directions {
    text: Option<TextVector>,
    image: Option<ImageVector>
}

impl Directions {
    /// Returns the average similarity of the text and the image.
    fn similarity(&self, other: &Directions) -> f32 {
        let text = self.text.as_ref().zip(other.text.as_ref()).map(|(a, b)| dot(a, b));
        let image = self.image.as_ref().zip(other.image.as_ref()).map(|(a, b)| dot(a, b));

        match (text, image) {
            (Some(text), Some(image)) => (text + image) / 2.0,
            (Some(similarity), None) | (None, Some(similarity)) => similarity,
            (None, None) => 0.0
        }
    }
}

/// Creates a thread pool for a model. By default, `candle` uses all cores, and we only want to use one.
fn single_threaded_pool() -> anyhow::Result<ThreadPool> {
    Ok(ThreadPoolBuilder::new().num_threads(1).build()?)
}

fn average<'a, const N: usize>(vectors: impl Iterator<Item = &'a [f32; N]>) -> [f32; N] {
    let mut sum = [0.0; N];
    let mut count = 0;

    for vector in vectors {
        count += 1;
        for (total, value) in sum.iter_mut().zip(vector) {
            *total += value;
        }
    }

    sum.map(|total| total / count.max(1) as f32)
}

/// Returns the normalized direction from `origin` to `vector`.
fn direction<const N: usize>(vector: &[f32; N], origin: &[f32; N]) -> [f32; N] {
    let difference: [f32; N] = std::array::from_fn(|index| vector[index] - origin[index]);
    let length = dot(&difference, &difference).sqrt().max(f32::EPSILON);

    difference.map(|value| value / length)
}

fn dot<const N: usize>(a: &[f32; N], b: &[f32; N]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn mean_of_highest(mut values: Vec<f32>, count: usize) -> f32 {
    values.sort_by(|a, b| b.total_cmp(a));
    values.truncate(count);

    values.iter().sum::<f32>() / values.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn content(text: Option<usize>, image: Option<usize>) -> PostContent {
        PostContent {
            text: text.map(|index| Box::new(std::array::from_fn(|i| if i == index { 1.0 } else { 0.0 }))),
            image: image.map(|index| Box::new(std::array::from_fn(|i| if i == index { 1.0 } else { 0.0 }))),
            contention: None
        }
    }

    #[test]
    fn finds_posts_similar_to_likes() {
        let mut store = ContentStore::default();
        store.insert("liked".to_string(), content(Some(0), Some(0)), 0);
        store.insert("both".to_string(), content(Some(0), Some(0)), 0);
        store.insert("only text".to_string(), content(Some(0), None), 0);
        store.insert("different".to_string(), content(Some(1), Some(1)), 0);

        let posts = ["both", "only text", "different", "unread"].map(str::to_string);
        let similarities = store.similarities_to_likes(&posts, &VecDeque::from(["liked".to_string()]));

        assert!(similarities[0] > 0.9);
        assert!(similarities[1] > 0.9);
        assert!(similarities[2] < 0.0);
        assert_eq!(similarities[3], 0.0);
    }

    #[test]
    fn survives_being_saved() {
        let mut store = ContentStore::default();
        store.insert("post".to_string(), content(Some(3), None), 5);

        let json = serde_json::to_string(&store).unwrap();
        let loaded: ContentStore = serde_json::from_str(&json).unwrap();
        let post = &loaded.posts["post"];

        assert_eq!(post.content.text, store.posts["post"].content.text);
        assert!(post.content.image.is_none());
        assert_eq!(post.last_used_us, 5);
    }
}
