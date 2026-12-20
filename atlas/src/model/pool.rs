use std::num::NonZeroU32;

use super::{vector, Vector};

/// How many vectors are stored in each chunk of the pool, which is 1 MiB of memory.
const CHUNK_LENGTH: usize = 4096;

/// Refers to a vector in a `VectorPool`. Only valid until it's removed from the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorId(NonZeroU32);

impl VectorId {
    fn index(self) -> usize {
        self.0.get() as usize - 1
    }
}

/// Represents a vector pool. This is implemented by a free-list.
#[derive(Default)]
pub struct VectorPool {
    chunks: Vec<Box<[Vector; CHUNK_LENGTH]>>,
    length: usize,
    free: Vec<VectorId>
}

impl VectorPool {
    pub fn insert(&mut self, value: Vector) -> VectorId {
        if let Some(id) = self.free.pop() {
            *self.get_mut(id) = value;
            return id;
        }

        if self.length == self.chunks.len() * CHUNK_LENGTH {
            self.chunks.push(Box::new([vector::ZERO; CHUNK_LENGTH]));
        }

        self.length += 1;
        let id = VectorId(NonZeroU32::new(self.length as u32).expect("The pool has more than 2^32 vectors."));
        *self.get_mut(id) = value;
        id
    }

    pub fn remove(&mut self, id: VectorId) {
        self.free.push(id);
    }

    pub fn get(&self, id: VectorId) -> &Vector {
        &self.chunks[id.index() / CHUNK_LENGTH][id.index() % CHUNK_LENGTH]
    }

    pub fn get_mut(&mut self, id: VectorId) -> &mut Vector {
        &mut self.chunks[id.index() / CHUNK_LENGTH][id.index() % CHUNK_LENGTH]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(value: f32) -> Vector {
        [value; crate::model::DIMENSIONS]
    }

    #[test]
    fn keeps_values_across_chunks() {
        let mut pool = VectorPool::default();
        let ids: Vec<_> = (0..CHUNK_LENGTH + 10).map(|index| pool.insert(filled(index as f32))).collect();

        for (index, id) in ids.iter().enumerate() {
            assert_eq!(pool.get(*id), &filled(index as f32));
        }
    }

    #[test]
    fn reuses_removed_slots() {
        let mut pool = VectorPool::default();
        let first = pool.insert(filled(1.0));
        let second = pool.insert(filled(2.0));

        pool.remove(first);
        let third = pool.insert(filled(3.0));

        assert_eq!(third, first);
        assert_eq!(pool.get(third), &filled(3.0));
        assert_eq!(pool.get(second), &filled(2.0));
    }
}
