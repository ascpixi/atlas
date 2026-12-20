use std::collections::HashMap;

pub mod text;

use text::{TextVector, TEXT_DIMENSIONS};

/// How many of the most similar likes we compare a post to.
const CLOSEST_LIKES: usize = 10;

/// How long to remember posts that nobody needs anymore.
const REMEMBER_UNUSED_US: u64 = 3_600_000_000;

struct ReadPost {
    /// This is `None` if the post has no meaningful text, or if it doesn't exist anymore.
    text: Option<Box<TextVector>>,

    last_used_us: u64
}

/// Represents the content of all posts we've read, by their AT URI.
#[derive(Default)]
pub struct ContentStore {
    posts: HashMap<String, ReadPost>
}

impl ContentStore {
    pub fn insert(&mut self, post: String, text: Option<Box<TextVector>>, now_us: u64) {
        self.posts.insert(post, ReadPost { text, last_used_us: now_us });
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

    /// Returns how similar the text of each post is to the ones the viewer liked. Posts that don't have
    /// any text, or that we haven't read yet, get a 0.
    pub fn similarities<'a>(&self, posts: &[String], likes: impl Iterator<Item = &'a String>) -> Vec<f32> {
        let texts: Vec<_> = posts.iter().map(|post| self.text(post)).collect();

        // All texts are somewhat similar to each other. Subtracting the average one leaves us with what
        // makes each of them different.
        let average = average(texts.iter().copied().flatten());
        let liked_texts: Vec<_> = likes.map(|post| self.text(post).map(|text| direction(text, &average))).collect();

        texts
            .into_iter()
            .map(|text| {
                let Some(text) = text else {
                    return 0.0;
                };

                let text = direction(text, &average);
                let similarities = liked_texts
                    .iter()
                    .map(|liked| liked.as_ref().map_or(0.0, |liked| dot(&text, liked)))
                    .collect();

                mean_of_highest(similarities, CLOSEST_LIKES)
            })
            .collect()
    }

    fn text(&self, post: &str) -> Option<&TextVector> {
        self.posts.get(post)?.text.as_deref()
    }
}

fn average<'a>(vectors: impl Iterator<Item = &'a TextVector>) -> TextVector {
    let mut sum = [0.0; TEXT_DIMENSIONS];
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
fn direction(vector: &TextVector, origin: &TextVector) -> TextVector {
    let difference: TextVector = std::array::from_fn(|index| vector[index] - origin[index]);
    let length = dot(&difference, &difference).sqrt().max(f32::EPSILON);

    difference.map(|value| value / length)
}

fn dot(a: &TextVector, b: &TextVector) -> f32 {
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

    fn vector(x: f32, y: f32) -> Option<Box<TextVector>> {
        let mut vector = Box::new([0.0; TEXT_DIMENSIONS]);
        (vector[0], vector[1]) = (x, y);

        Some(vector)
    }

    #[test]
    fn finds_posts_similar_to_likes() {
        let mut content = ContentStore::default();
        content.insert("liked".to_string(), vector(1.0, 0.0), 0);
        content.insert("similar".to_string(), vector(0.9, 0.1), 0);
        content.insert("different".to_string(), vector(0.0, 1.0), 0);
        content.insert("empty".to_string(), None, 0);

        let posts = ["similar", "different", "empty", "unread"].map(str::to_string);
        let similarities = content.similarities(&posts, ["liked".to_string()].iter());

        assert!(similarities[0] > 0.9);
        assert!(similarities[1] < 0.0);
        assert_eq!(similarities[2..], [0.0, 0.0]);
    }
}
