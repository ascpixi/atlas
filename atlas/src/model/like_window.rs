use std::hash::BuildHasher;
use std::mem::size_of;

use super::{ActorId, PostKey};

/// Remembers the likes we counted most recently. This is needed, because Bluesky (or, more precisely,
/// the AT Protocol) does not tell us precise like counts on each post. A like is its own entity,
/// and we only get like *events* from Jetstream, which we cannot keep in memory because of its sheer size.
/// 
/// Instead, this is a rolling window of a set size, which de-duplicates (and detects duplicate) likes within
/// an arbitrary time window. The larger this window is, the more duplicate likes it will catch.
///
/// We store likes in a ring, with the oldest being first. There are two open-addressing hash tables with
/// linear probing that point into it:
///
/// ```text
///                      by_pair: u64 per position                       ring: 16 bytes per like
///                                                                      +--------------------+
/// hash(liker, post) --> +-----------+---------+---------+--------+     | liker, author, tid | <- oldest
///                       | record fp | unliked |  dupes  | slot+1 |-----> liker, author, tid |
///                       +-----------+---------+---------+--------+     | ...                |
///                         32 bits     1 bit     7 bits   24 bits       | liker, author, tid | <- newest
///                            |                                         |                    | <- next
///                            |                                         +--------------------+
///                            |                                                   ^
///                            v                                                   |
///                      by_record: u32 per position                               |
///                                                                                |
/// hash(record fp) ---> +--------+                                                |
///                      | slot+1 |------------------------------------------------+
///                      +--------+
/// ```
///
/// The fields of interest are `by_pair` and `by_record`:
/// - `by_pair` tells us whether a given account has liked a given post,
/// - `by_record` tells us which like did unlikes delete.
///
/// Throughout this file, a *slot* is an index into `ring`, and a *position* is an index into one of
/// the two hash tables. The value at a position always leads back to a slot.
pub struct LikeWindow {
    /// The likes themselves, in the order we counted them.
    ring: Box<[Entry]>,

    /// The slot in `ring` where we put the next like. Once the ring is full, this is also the slot of
    /// the oldest like, which the next one replaces.
    next: usize,

    /// Finds a like by its liker and post. Each value packs the slot of the like together with a few
    /// things we need to know about it (see `PairValue` for the layout). A value of zero means that
    /// the position is empty.
    by_pair: Box<[u64]>,

    /// Finds a like by the fingerprint of its like record. Each value is the slot of the like plus one,
    /// so that a value of zero can mean that the position is empty.
    by_record: Box<[u32]>,

    hasher: foldhash::fast::RandomState
}

/// Represents a single like.
#[derive(Clone, Copy, Default)]
struct Entry {
    tid: u64,
    liker: ActorId,
    author: ActorId
}

impl Entry {
    fn post(&self) -> PostKey {
        PostKey { author: self.author, tid: self.tid }
    }
}

/// Reads and builds the values stored in `by_pair`.
// See above for the bit structure of `by_pair`
struct PairValue;

impl PairValue {
    const SLOT_MASK: u64 = (1 << 24) - 1;
    const DUPES_SHIFT: u32 = 24;
    const DUPES_MASK: u64 = 0x7f << Self::DUPES_SHIFT;
    const UNLIKED_BIT: u64 = 1 << 31;
    const RECORD_SHIFT: u32 = 32;

    fn new(slot: usize, dupes: u8, unliked: bool, record: u32) -> u64 {
        (slot as u64 + 1)
            | (dupes as u64) << Self::DUPES_SHIFT
            | (if unliked { Self::UNLIKED_BIT } else { 0 })
            | (record as u64) << Self::RECORD_SHIFT
    }

    fn slot(value: u64) -> usize {
        (value & Self::SLOT_MASK) as usize - 1
    }

    fn dupes(value: u64) -> u8 {
        ((value & Self::DUPES_MASK) >> Self::DUPES_SHIFT) as u8
    }

    fn is_unliked(value: u64) -> bool {
        value & Self::UNLIKED_BIT != 0
    }

    fn record(value: u64) -> u32 {
        (value >> Self::RECORD_SHIFT) as u32
    }
}

/// The most duplicate likes we count for a single like.
const MAX_DUPES: u8 = 0x7f; // PairValue stores that in 7 bits

/// The largest share of each hash table that we fill, as a percentage.
// We're doing linear probing, and when we have >3/4 load, lookups become quite slow
const MAX_LOAD: f64 = 0.75;

/// What happened when a user liked a post.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LikeOutcome {
    /// The user didn't like the post in question within the window.
    New,

    /// The user had liked then un-liked the post, and now liked it again.
    Relike,

    /// The user liked the post twice, without an un-like, suggesting either a malfunctioning client, or
    /// an attempt to inflate like numbers. This specifies how many duplicate likes the user created
    /// for the post so far.
    Duplicate { dupes: u8 }
}

impl LikeOutcome {
    pub fn counts(self) -> bool {
        !matches!(self, LikeOutcome::Duplicate { .. })
    }

    /// Returns how many duplicate likes the user created for the post so far, which is zero unless
    /// this like is a duplicate.
    pub fn dupes(self) -> u8 {
        match self {
            LikeOutcome::Duplicate { dupes } => dupes,
            LikeOutcome::New | LikeOutcome::Relike => 0
        }
    }
}

/// Maps a hash to a position in a table of the given length. This uses the upper bits of the hash, as
/// described by Daniel Lemire in https://lemire.me/blog/2016/06/27/a-fast-alternative-to-the-modulo-reduction/.
fn position_of(hash: u64, length: usize) -> usize {
    ((hash as u128 * length as u128) >> 64) as usize
}

/// Spreads a 32-bit record fingerprint over all 64 bits.
fn record_hash(record: u32) -> u64 {
    (record as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) // fibonnaci hashing 
}

/// Returns whether `position` lies after `start` and no later than `end`, where the range may wrap
/// around from the end of a table to its start.
fn is_cyclically_within(position: usize, start: usize, end: usize) -> bool {
    if start <= end {
        start < position && position <= end
    } else {
        start < position || position <= end
    }
}

impl LikeWindow {
    /// Creates a window that takes up at most `budget_bytes` of memory.
    pub fn with_budget(budget_bytes: usize) -> LikeWindow {
        let bytes_for = |likes: usize| {
            let table_length = Self::table_length_for(likes);
            likes * size_of::<Entry>() + table_length * (size_of::<u64>() + size_of::<u32>())
        };

        let per_like = size_of::<Entry>() as f64 + (size_of::<u64>() + size_of::<u32>()) as f64 / MAX_LOAD;
        let mut likes = ((budget_bytes as f64 / per_like) as usize).clamp(1, PairValue::SLOT_MASK as usize - 1);
        while likes > 1 && bytes_for(likes) > budget_bytes {
            likes -= 1;
        }

        let table_length = Self::table_length_for(likes);
        LikeWindow {
            ring: vec![Entry::default(); likes].into_boxed_slice(),
            next: 0,
            by_pair: vec![0; table_length].into_boxed_slice(),
            by_record: vec![0; table_length].into_boxed_slice(),
            hasher: foldhash::fast::RandomState::default()
        }
    }

    fn table_length_for(likes: usize) -> usize {
        ((likes as f64 / MAX_LOAD).ceil() as usize).max(likes + 1)
    }

    /// How many likes the window holds once it's full.
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.ring.len()
    }

    /// Records that `liker` liked `post` with a like record whose fingerprint is `record`.
    pub fn like(&mut self, liker: ActorId, post: PostKey, record: u64) -> LikeOutcome {
        // `PairValue` only has room for 32 bits of the fingerprint.
        let record = (record >> 32) as u32;

        if let Some(position) = self.find_pair(liker, post) {
            let value = self.by_pair[position];
            let slot = PairValue::slot(value);

            if !PairValue::is_unliked(value) {
                // The account still likes this post, so this is a second like record for it.
                // This usually doesn't happen for most Bluesky clients. We note this down.
                let dupes = PairValue::dupes(value).saturating_add(1).min(MAX_DUPES);
                self.by_pair[position] = PairValue::new(slot, dupes, false, PairValue::record(value));
                return LikeOutcome::Duplicate { dupes };
            }

            // This is a re-like; the user unliked the post before, so they're all good
            self.by_pair[position] = PairValue::new(slot, PairValue::dupes(value), false, record);
            self.insert_record(slot, record);
            return LikeOutcome::Relike;
        }

        // As far as the window is concerned, the account hasn't liked this post before.
        // Of course, the window has a limited size, thus someone that wants to drip-feed themselves with
        // fake likes technically can do it, but it'd be slow enough for it not to matter in the grand scheme of things.
        let slot = self.next;
        if self.ring[slot].tid != 0 {
            self.evict(slot);
        }

        self.ring[slot] = Entry { tid: post.tid, liker, author: post.author };
        self.next = (self.next + 1) % self.ring.len();

        self.insert_pair(PairValue::new(slot, 0, false, record));
        self.insert_record(slot, record);
        LikeOutcome::New
    }

    /// Records that `liker` deleted the like record with the fingerprint `record`, and returns which
    /// post it liked, if that like is in the window and counted.
    pub fn unlike(&mut self, liker: ActorId, record: u64) -> Option<PostKey> {
        let record = (record >> 32) as u32;
        let record_position = self.find_record(liker, record)?;
        let slot = self.by_record[record_position] as usize - 1;

        self.remove_record_at(record_position);

        let pair_position = self.pair_position_of(slot);
        self.by_pair[pair_position] |= PairValue::UNLIKED_BIT;

        Some(self.ring[slot].post())
    }

    /// Evicts the like record in the given slot, freeing it for the next one.
    fn evict(&mut self, slot: usize) {
        let pair_position = self.pair_position_of(slot);
        let value = self.by_pair[pair_position];

        // To move other values around in `by_record`, we have to know their fingerprints, and those
        // live in `by_pair` (see `record_of`). So this like has to leave `by_record` while it's still
        // in `by_pair`. Removing it from `by_record` doesn't touch `by_pair`, so `pair_position`
        // stays valid.
        if !PairValue::is_unliked(value) {
            let record_position = self.record_position_of(slot, PairValue::record(value));
            self.remove_record_at(record_position);
        }

        self.remove_pair_at(pair_position);
        self.ring[slot] = Entry::default();
    }

    /// Returns the position that comes after `position` in a table of the given length, wrapping
    /// around to the start after the last one.
    fn after(position: usize, length: usize) -> usize {
        if position + 1 == length { 0 } else { position + 1 }
    }

    /// Returns the position in `by_pair` where looking for the like in the given slot starts.
    fn pair_home(&self, slot: usize) -> usize {
        let entry = self.ring[slot];
        let hash = self.hasher.hash_one((entry.liker, entry.author, entry.tid));
        position_of(hash, self.by_pair.len())
    }

    /// Returns the position in `by_record` where looking for a like with the given record fingerprint starts.
    fn record_home(&self, record: u32) -> usize {
        position_of(record_hash(record), self.by_record.len())
    }

    /// Returns the record fingerprint of the like in the given slot.
    fn record_of(&self, slot: usize) -> u32 {
        PairValue::record(self.by_pair[self.pair_position_of(slot)])
    }

    /// Returns the position in `by_pair` of the like of `liker` on `post`, if it's in the window.
    fn find_pair(&self, liker: ActorId, post: PostKey) -> Option<usize> {
        let hash = self.hasher.hash_one((liker, post.author, post.tid));
        let mut position = position_of(hash, self.by_pair.len());

        loop {
            let value = self.by_pair[position];
            if value == 0 {
                return None;
            }

            let entry = self.ring[PairValue::slot(value)];
            if entry.liker == liker && entry.post() == post {
                return Some(position);
            }

            position = Self::after(position, self.by_pair.len());
        }
    }

    /// Returns the position in `by_record` of the like of `liker` with the given record fingerprint,
    /// if it's in the window and wasn't deleted.
    fn find_record(&self, liker: ActorId, record: u32) -> Option<usize> {
        let mut position = self.record_home(record);

        loop {
            let value = self.by_record[position];
            if value == 0 {
                return None;
            }

            let slot = value as usize - 1;
            if self.ring[slot].liker == liker && self.record_of(slot) == record {
                return Some(position);
            }

            position = Self::after(position, self.by_record.len());
        }
    }

    /// Returns the position in `by_pair` of the like in the given slot.
    fn pair_position_of(&self, slot: usize) -> usize {
        let mut position = self.pair_home(slot);
        while PairValue::slot(self.by_pair[position]) != slot {
            position = Self::after(position, self.by_pair.len());
        }

        position
    }

    /// Returns the position in `by_record` of the like in the given slot, which has the given record fingerprint.
    fn record_position_of(&self, slot: usize, record: u32) -> usize {
        let mut position = self.record_home(record);
        while self.by_record[position] as usize != slot + 1 {
            position = Self::after(position, self.by_record.len());
        }

        position
    }

    fn insert_pair(&mut self, value: u64) {
        let mut position = self.pair_home(PairValue::slot(value));
        while self.by_pair[position] != 0 {
            position = Self::after(position, self.by_pair.len());
        }

        self.by_pair[position] = value;
    }

    fn insert_record(&mut self, slot: usize, record: u32) {
        let mut position = self.record_home(record);
        while self.by_record[position] != 0 {
            position = Self::after(position, self.by_record.len());
        }

        self.by_record[position] = slot as u32 + 1;
    }

    // Removing a value from a table with linear probing takes some care. A lookup starts at the home
    // position of a value and walks forward until it finds it, or reaches an empty position. If we
    // simply emptied the position of the value we remove, lookups for any value that had to walk
    // past it would now stop early, and never find it.
    //
    // So, after making the hole, we keep walking forward until the next empty position, and move
    // every value whose lookup would pass the hole back into it, which leaves a new hole where that
    // value used to be. A value can stay put if its home lies after the hole, since its lookup never
    // reaches the hole at all. This is Algorithm R from section 6.4 of Knuth's "The Art of Computer
    // Programming, Volume 3", https://seriouscomputerist.atariverse.com/media/pdf/book/Art%20of%20Computer%20Programming%20-%20Volume%203%20(Sorting%20&%20Searching).pdf

    fn remove_pair_at(&mut self, mut hole: usize) {
        let mut position = hole;
        loop {
            position = Self::after(position, self.by_pair.len());

            let value = self.by_pair[position];
            if value == 0 {
                break;
            }

            if !is_cyclically_within(self.pair_home(PairValue::slot(value)), hole, position) {
                self.by_pair[hole] = value;
                hole = position;
            }
        }

        self.by_pair[hole] = 0;
    }

    fn remove_record_at(&mut self, mut hole: usize) {
        let mut position = hole;
        loop {
            position = Self::after(position, self.by_record.len());

            let value = self.by_record[position];
            if value == 0 {
                break;
            }

            if !is_cyclically_within(self.record_home(self.record_of(value as usize - 1)), hole, position) {
                self.by_record[hole] = value;
                hole = position;
            }
        }

        self.by_record[hole] = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    fn post(tid: u64) -> PostKey {
        PostKey { author: 7, tid }
    }

    fn record(n: u64) -> u64 {
        n << 32
    }

    #[test]
    fn counts_each_like_once() {
        let mut window = LikeWindow::with_budget(4096);

        assert_eq!(window.like(1, post(10), record(100)), LikeOutcome::New);
        assert_eq!(window.like(2, post(10), record(200)), LikeOutcome::New);
        assert_eq!(window.like(1, post(10), record(101)), LikeOutcome::Duplicate { dupes: 1 });
        assert_eq!(window.like(1, post(10), record(102)), LikeOutcome::Duplicate { dupes: 2 });
    }

    #[test]
    fn takes_back_deleted_likes() {
        let mut window = LikeWindow::with_budget(4096);

        assert_eq!(window.like(1, post(10), record(100)), LikeOutcome::New);
        assert_eq!(window.unlike(2, record(100)), None);
        assert_eq!(window.unlike(1, record(100)), Some(post(10)));
        assert_eq!(window.unlike(1, record(100)), None);
        assert_eq!(window.like(1, post(10), record(101)), LikeOutcome::Relike);
        assert_eq!(window.unlike(1, record(101)), Some(post(10)));
        assert_eq!(window.like(1, post(10), record(102)), LikeOutcome::Relike);
        assert_eq!(window.like(1, post(10), record(103)), LikeOutcome::Duplicate { dupes: 1 });
        assert_eq!(window.unlike(1, record(999)), None);
    }

    #[test]
    fn forgets_the_oldest_likes_once_full() {
        let mut window = LikeWindow::with_budget(4096);
        let capacity = window.capacity() as u64;

        for tid in 1..=capacity {
            assert_eq!(window.like(1, post(tid), record(tid)), LikeOutcome::New);
        }

        assert_eq!(window.like(1, post(capacity + 1), record(capacity + 1)), LikeOutcome::New);
        assert_eq!(window.unlike(1, record(1)), None);
        assert_eq!(window.like(1, post(1), record(1000)), LikeOutcome::New);
        assert_eq!(window.unlike(1, record(capacity)), Some(post(capacity)));
    }

    struct ModelLike {
        liker: ActorId,
        post: PostKey,
        record: u32,
        dupes: u8,
        unliked: bool
    }

    #[test]
    fn matches_a_simple_model() {
        let mut window = LikeWindow::with_budget(2048);
        let capacity = window.capacity();
        let mut model: VecDeque<ModelLike> = VecDeque::new();

        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };

        let mut next_record = 1u32;
        for _ in 0..200_000 {
            let liker = random(6) as ActorId;
            let post = post(random(40) + 1);

            if random(3) == 0 {
                let known = model.iter().filter(|like| !like.unliked).nth(random(capacity as u64) as usize);
                let (unliker, target) = known.map(|like| (like.liker, like.record)).unwrap_or((liker, u32::MAX));

                let expected = model
                    .iter_mut()
                    .find(|like| like.liker == unliker && like.record == target && !like.unliked)
                    .map(|like| {
                        like.unliked = true;
                        like.post
                    });

                assert_eq!(window.unlike(unliker, (target as u64) << 32), expected);
                continue;
            }

            let record = next_record;
            next_record += 1;

            let outcome = window.like(liker, post, (record as u64) << 32);
            let expected = match model.iter_mut().find(|like| like.liker == liker && like.post == post) {
                Some(like) => {
                    if like.unliked {
                        like.unliked = false;
                        like.record = record;
                        LikeOutcome::Relike
                    } else {
                        like.dupes = (like.dupes + 1).min(MAX_DUPES);
                        LikeOutcome::Duplicate { dupes: like.dupes }
                    }
                }

                None => {
                    if model.len() == capacity {
                        model.pop_front();
                    }

                    model.push_back(ModelLike { liker, post, record, dupes: 0, unliked: false });
                    LikeOutcome::New
                }
            };

            assert_eq!(outcome, expected);
        }
    }

    #[test]
    fn stays_within_budget() {
        // We should never go more than the budget!! We already take a buncha memory storing all the Bluesky data 
        let budget = 32 << 20;
        let window = LikeWindow::with_budget(budget);

        let used = window.ring.len() * size_of::<Entry>()
            + window.by_pair.len() * size_of::<u64>()
            + window.by_record.len() * size_of::<u32>();

        assert_eq!(size_of::<Entry>(), 16);
        assert!(used <= budget);
        assert!(window.capacity() >= 1_000_000);
        assert!(window.capacity() as f64 <= window.by_pair.len() as f64 * MAX_LOAD);
    }
}
