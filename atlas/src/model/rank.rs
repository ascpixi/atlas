use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};

use serde::Serialize;

use super::{vector, ActorId, Model, PostKey, Reply, Vector};

/// How many candidates to keep for each post in the feed. We need more than one, since we skip
/// some of them to avoid showing the same author too often.
const CANDIDATES_PER_SLOT: usize = 10;

/// How much more important the author of an in-network post is than its popularity.
const IN_NETWORK_AUTHOR_SCALE: f32 = 1000.0;

/// Posts that are at least this similar to one the viewer asked to see less of are pushed down.
const LESS_SIMILARITY_THRESHOLD: f32 = 0.5;

/// How far to push down said posts. The more similar they are, the bigger the penalty.
const LESS_PENALTY: f32 = 2.0;

/// Represents the reason why a post is in the feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Source {
    /// The viewer already likes the author.
    InNetwork,

    /// The post was liked by people with similar interests.
    OutOfNetwork,

    /// We don't know what the viewer likes, so we recommend popular posts instead.
    Popular
}

/// Represents the person we're making the feed for.
#[derive(Default)]
pub struct Viewer {
    /// The normalized interests of the viewer.
    pub interests: Option<Vector>,

    /// How much the viewer likes each author.
    pub authors: HashMap<ActorId, f32>,

    pub muted: HashSet<ActorId>,

    /// The posts the viewer has already seen or liked.
    pub excluded: HashSet<PostKey>,

    /// The normalized vectors of posts the viewer asked to see less of.
    pub less: Vec<Vector>
}

pub struct RankOptions {
    /// How many likes a post needs before we recommend it.
    pub min_likes: u32,

    /// How much of the feed is out-of-network, from 0 to 1.
    pub out_of_network_share: f32,

    /// The most posts a single author can have in the feed.
    pub max_per_author: usize,

    pub length: usize
}

#[derive(Debug, Clone, Copy)]
pub struct Pick {
    pub post: PostKey,
    pub source: Source,
    pub score: f32
}

/// Returns the feed for the given viewer, best posts first.
pub fn rank(model: &Model, viewer: &Viewer, options: &RankOptions) -> Vec<Pick> {
    let pool_size = options.length * CANDIDATES_PER_SLOT;
    let mut in_network = TopScores::new(pool_size);
    let mut out_of_network = TopScores::new(pool_size);

    for (key, post) in model.posts() {
        if post.likes < options.min_likes {
            continue;
        }

        let Some(likers) = post.likers_sum() else {
            continue;
        };

        if viewer.excluded.contains(key) || viewer.muted.contains(&key.author) {
            continue;
        }

        let author_weight = viewer.authors.get(&key.author).copied().unwrap_or(0.0);
        let is_in_network = author_weight > 0.0;

        if !is_eligible(post.reply, is_in_network, viewer) {
            continue;
        }

        let popularity = (post.likes as f32).ln();

        if is_in_network {
            in_network.push(author_weight * IN_NETWORK_AUTHOR_SCALE + popularity, *key);
        } else {
            let score = match &viewer.interests {
                Some(interests) => vector::cosine_with_unit(interests, likers),
                None => popularity
            };

            out_of_network.push(score, *key);
        }
    }

    let out_of_network_source = match viewer.interests {
        Some(_) => Source::OutOfNetwork,
        None => Source::Popular
    };

    let in_network = in_network.into_sorted(Source::InNetwork);
    let mut out_of_network = out_of_network.into_sorted(out_of_network_source);

    if !viewer.less.is_empty() {
        for pick in &mut out_of_network {
            pick.score -= less_penalty(model, pick.post, &viewer.less);
        }

        out_of_network.sort_by(|a, b| b.score.total_cmp(&a.score));
    }

    blend(in_network, out_of_network, options)
}

/// Returns `true` if a post can be in the feed. Replies don't make much sense on their own, so we
/// only allow them if the viewer likes both authors.
fn is_eligible(reply: Reply, is_in_network: bool, viewer: &Viewer) -> bool {
    match reply {
        Reply::None => true,
        Reply::To(parent) => is_in_network && parent.is_some_and(|parent| viewer.authors.contains_key(&parent))
    }
}

fn less_penalty(model: &Model, post: PostKey, less: &[Vector]) -> f32 {
    let Some(post_vector) = model.post_vector(post) else {
        return 0.0;
    };

    let closest = less
        .iter()
        .map(|less| vector::dot(less, &post_vector))
        .fold(f32::MIN, f32::max);

    (closest - LESS_SIMILARITY_THRESHOLD).max(0.0) * LESS_PENALTY
}

/// Mixes two ranked lists of posts into one feed. The same author never appears twice in a row.
/// The feed may end up shorter than `options.length` if we run out of posts.
fn blend(mut in_network: Vec<Pick>, mut out_of_network: Vec<Pick>, options: &RankOptions) -> Vec<Pick> {
    let mut feed: Vec<Pick> = Vec::with_capacity(options.length);
    let mut posts_per_author: HashMap<ActorId, usize> = HashMap::new();
    let mut out_of_network_count = 0;

    while feed.len() < options.length {
        let previous_author = feed.last().map(|pick| pick.post.author);
        let take_next = |list: &mut Vec<Pick>| {
            let position = list.iter().position(|pick| {
                let author_posts = posts_per_author.get(&pick.post.author).copied().unwrap_or(0);
                previous_author != Some(pick.post.author) && author_posts < options.max_per_author
            })?;

            Some(list.remove(position))
        };

        // Pick an out-of-network post if we don't have enough of them yet.
        let wanted_out_of_network = options.out_of_network_share * (feed.len() + 1) as f32;
        let prefers_out_of_network = (out_of_network_count as f32) < wanted_out_of_network;

        let picked = if prefers_out_of_network {
            take_next(&mut out_of_network).or_else(|| take_next(&mut in_network))
        } else {
            take_next(&mut in_network).or_else(|| take_next(&mut out_of_network))
        };

        let Some(picked) = picked else {
            break;
        };

        if picked.source != Source::InNetwork {
            out_of_network_count += 1;
        }

        *posts_per_author.entry(picked.post.author).or_default() += 1;
        feed.push(picked);
    }

    feed
}

/// Keeps only the `capacity` highest-scoring posts.
struct TopScores {
    capacity: usize,
    heap: BinaryHeap<Reverse<Scored>>
}

struct Scored {
    score: f32,
    post: PostKey
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Scored {}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score).then(self.post.cmp(&other.post))
    }
}

impl TopScores {
    fn new(capacity: usize) -> TopScores {
        TopScores { capacity, heap: BinaryHeap::with_capacity(capacity + 1) }
    }

    fn push(&mut self, score: f32, post: PostKey) {
        if self.heap.len() < self.capacity {
            self.heap.push(Reverse(Scored { score, post }));
            return;
        }

        let lowest = self.heap.peek().map(|Reverse(lowest)| lowest.score);
        if lowest.is_some_and(|lowest| score > lowest) {
            self.heap.pop();
            self.heap.push(Reverse(Scored { score, post }));
        }
    }

    /// Returns the kept posts, highest score first.
    fn into_sorted(self, source: Source) -> Vec<Pick> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse(Scored { score, post })| Pick { post, source, score })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picks(authors: &[ActorId], source: Source) -> Vec<Pick> {
        authors
            .iter()
            .enumerate()
            .map(|(index, &author)| Pick { post: PostKey { author, tid: index as u64 }, source, score: 0.0 })
            .collect()
    }

    fn options(length: usize) -> RankOptions {
        RankOptions { min_likes: 2, out_of_network_share: 0.5, max_per_author: 2, length }
    }

    #[test]
    fn mixes_both_lists() {
        let feed = blend(picks(&[1, 2, 3], Source::InNetwork), picks(&[4, 5, 6], Source::OutOfNetwork), &options(6));
        let sources: Vec<_> = feed.iter().map(|pick| pick.source).collect();

        assert_eq!(sources, [
            Source::OutOfNetwork, Source::InNetwork,
            Source::OutOfNetwork, Source::InNetwork,
            Source::OutOfNetwork, Source::InNetwork
        ]);
    }

    #[test]
    fn spreads_out_authors() {
        let feed = blend(picks(&[1, 1, 1, 1, 2], Source::InNetwork), Vec::new(), &options(10));
        let authors: Vec<_> = feed.iter().map(|pick| pick.post.author).collect();

        assert_eq!(authors, [1, 2, 1]);
    }

    #[test]
    fn keeps_the_highest_scores() {
        let mut top = TopScores::new(2);
        for (score, tid) in [(0.1, 1), (0.9, 2), (0.5, 3), (0.7, 4)] {
            top.push(score, PostKey { author: 0, tid });
        }

        let tids: Vec<_> = top.into_sorted(Source::Popular).iter().map(|pick| pick.post.tid).collect();
        assert_eq!(tids, [2, 4]);
    }
}
