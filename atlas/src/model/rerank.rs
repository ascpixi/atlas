use super::rank::Pick;
use super::ActorId;

const CONTENT_WEIGHT: f32 = 1.0;
const POPULARITY_WEIGHT: f32 = 0.5;
const CONTENTION_WEIGHT: f32 = -0.3;

/// How far to push down posts similar to the ones the viewer asked to see less of.
const LESS_PENALTY: f32 = 3.0;

/// The share of the feed that a single "show less like this" can push down.
const LESS_SHARE: f32 = 0.01;

/// How similar a post has to be for us to push it down.
const LESS_MIN_SIMILARITY: f32 = 0.4;

/// The most posts a single author can have in the feed.
const MAX_POSTS_PER_AUTHOR: usize = 2;

/// How many other posts there have to be between two posts by the same author.
const MIN_AUTHOR_DISTANCE: usize = 6;

/// Represents what we know about a post that has already been picked for the feed.
pub struct Candidate {
    pub pick: Pick,

    /// How similar the post is to the ones the viewer liked.
    pub similarity: f32,

    /// How similar the post is to each of the ones the viewer asked to see less of.
    pub less_similarities: Vec<f32>,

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

    let penalties = less_penalties(&candidates);

    let mut picks: Vec<_> = candidates
        .into_iter()
        .enumerate()
        .map(|(index, candidate)| Pick {
            score: order[index]
                + CONTENT_WEIGHT * content[index]
                + POPULARITY_WEIGHT * popularity[index]
                + CONTENTION_WEIGHT * contention[index]
                - LESS_PENALTY * penalties[index],
            ..candidate.pick
        })
        .collect();

    picks.sort_by(|a, b| b.score.total_cmp(&a.score));
    spread_out_authors(picks)
}

/// Returns how much to push down each post, from 0 to 1. Every "show less like this" only affects the few
/// posts closest to it.
fn less_penalties(candidates: &[Candidate]) -> Vec<f32> {
    let mut penalties: Vec<f32> = vec![0.0; candidates.len()];
    let less_count = candidates.first().map_or(0, |candidate| candidate.less_similarities.len());
    let affected_count = (candidates.len() as f32 * LESS_SHARE).round().max(1.0) as usize;

    for less in 0..less_count {
        let similarity = |index: usize| candidates[index].less_similarities[less];
        let mut closest: Vec<_> = (0..candidates.len()).collect();
        closest.sort_by(|&a, &b| similarity(b).total_cmp(&similarity(a)));

        for (position, &index) in closest.iter().take(affected_count).enumerate() {
            if similarity(index) >= LESS_MIN_SIMILARITY {
                let penalty = 1.0 - position as f32 / affected_count as f32;
                penalties[index] = penalties[index].max(penalty);
            }
        }
    }

    penalties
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

    fn candidate(author: ActorId) -> Candidate {
        Candidate { pick: pick(author), similarity: 0.1, less_similarities: Vec::new(), likes: 5, contention: None }
    }

    #[test]
    fn moves_similar_posts_up() {
        let mut candidates: Vec<_> = (0..20).map(candidate).collect();
        candidates[10].similarity = 0.9;

        let picks = rerank(candidates);
        let position = picks.iter().position(|pick| pick.post.author == 10);

        assert!(position < Some(10));
    }

    #[test]
    fn only_pushes_down_the_closest_posts() {
        let mut candidates: Vec<_> = (0..20).map(candidate).collect();
        for (index, candidate) in candidates.iter_mut().enumerate() {
            candidate.less_similarities = vec![if index == 0 { 0.9 } else { 0.8 }, 0.1];
        }

        let penalties = less_penalties(&candidates);
        assert_eq!(penalties[0], 1.0);
        assert!(penalties[1..].iter().all(|penalty| *penalty == 0.0));
    }

    #[test]
    fn keeps_authors_apart() {
        let picks = [1, 1, 1, 2, 3, 4, 5, 6, 7, 8].map(pick).to_vec();
        let authors: Vec<_> = spread_out_authors(picks).iter().map(|pick| pick.post.author).collect();

        assert_eq!(authors, [1, 2, 3, 4, 5, 6, 7, 1, 8]);
    }
}
