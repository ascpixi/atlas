use super::rank::Pick;
use super::ActorId;

const CONTENT_WEIGHT: f32 = 1.0;
const POPULARITY_WEIGHT: f32 = 0.5;
const CONTENTION_WEIGHT: f32 = -0.3;

/// The most posts a single author can have in the feed.
const MAX_POSTS_PER_AUTHOR: usize = 2;

/// How many other posts there have to be between two posts by the same author.
const MIN_AUTHOR_DISTANCE: usize = 6;

/// Represents what we know about a post that has already been picked for the feed.
pub struct Candidate {
    pub pick: Pick,

    /// How similar the post is to the ones the viewer liked.
    pub similarity: f32,

    pub likes: u32,

    /// How much people argue about the post. This is `None` if we don't know yet.
    pub contention: Option<f32>
}

/// Returns how much people argue about a post. Posts like these have a lot of replies and quotes, but not
/// that many likes.
pub fn contention(likes: u32, replies: u32, quotes: u32) -> f32 {
    ((replies + 2 * quotes + 1) as f32 / (likes + 5) as f32).ln()
}

/// Sorts the posts of a feed by their rank. `candidates` should be in the order `rank` returned them in.
pub fn rerank(candidates: Vec<Candidate>) -> Vec<Pick> {
    let order = standardize((0..candidates.len()).map(|position| -(position as f32)).collect());
    let content = standardize(candidates.iter().map(|candidate| candidate.similarity).collect());
    let popularity = standardize(candidates.iter().map(|candidate| (candidate.likes as f32).ln_1p()).collect());

    let known_contention: Vec<_> = candidates.iter().filter_map(|candidate| candidate.contention).collect();
    let average_contention = known_contention.iter().sum::<f32>() / known_contention.len().max(1) as f32;
    let contention = standardize(
        candidates.iter().map(|candidate| candidate.contention.unwrap_or(average_contention)).collect()
    );

    let mut picks: Vec<_> = candidates
        .into_iter()
        .enumerate()
        .map(|(index, candidate)| Pick {
            score: order[index]
                + CONTENT_WEIGHT * content[index]
                + POPULARITY_WEIGHT * popularity[index]
                + CONTENTION_WEIGHT * contention[index],
            ..candidate.pick
        })
        .collect();

    picks.sort_by(|a, b| b.score.total_cmp(&a.score));
    spread_out_authors(picks)
}

/// Scales the values to have a mean of 0 and a standard deviation of 1. For identical vectors, returns 0 for each value.
fn standardize(mut values: Vec<f32>) -> Vec<f32> {
    let count = values.len() as f32;
    let mean = values.iter().sum::<f32>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / count;
    let deviation = variance.sqrt().max(f32::EPSILON);

    for value in &mut values {
        *value = (*value - mean) / deviation;
    }

    values
}

/// Moves posts by the same author further apart. Posts that don't fit anywhere are removed.
fn spread_out_authors(mut picks: Vec<Pick>) -> Vec<Pick> {
    let mut feed: Vec<Pick> = Vec::with_capacity(picks.len());

    let fits = |feed: &[Pick], author: ActorId| {
        let recent = &feed[feed.len().saturating_sub(MIN_AUTHOR_DISTANCE)..];
        let author_posts = feed.iter().filter(|pick| pick.post.author == author).count();

        author_posts < MAX_POSTS_PER_AUTHOR && recent.iter().all(|pick| pick.post.author != author)
    };

    while let Some(position) = picks.iter().position(|pick| fits(&feed, pick.post.author)) {
        feed.push(picks.remove(position));
    }

    feed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::rank::Source;
    use crate::model::PostKey;

    fn pick(author: ActorId) -> Pick {
        Pick { post: PostKey { author, tid: 0 }, source: Source::OutOfNetwork, score: 0.0 }
    }

    #[test]
    fn moves_similar_posts_up() {
        let candidates = (0..20)
            .map(|author| Candidate {
                pick: pick(author),
                similarity: if author == 10 { 0.9 } else { 0.1 },
                likes: 5,
                contention: None
            })
            .collect();

        let picks = rerank(candidates);
        let position = picks.iter().position(|pick| pick.post.author == 10);

        assert!(position < Some(10));
    }

    #[test]
    fn keeps_authors_apart() {
        let picks = [1, 1, 1, 2, 3, 4, 5, 6, 7, 8].map(pick).to_vec();
        let authors: Vec<_> = spread_out_authors(picks).iter().map(|pick| pick.post.author).collect();

        assert_eq!(authors, [1, 2, 3, 4, 5, 6, 7, 1, 8]);
    }
}
