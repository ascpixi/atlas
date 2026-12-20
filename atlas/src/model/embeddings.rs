use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context};

use super::{Vector, DIMENSIONS};

/// Represents the normalized author embeddings exported by `training/train.py`.
pub struct Embeddings {
    vectors: Vec<f32>,
    rows: HashMap<Box<str>, u32>
}

#[derive(serde::Deserialize)]
struct Meta {
    authors: usize,
    dim: usize
}

impl Embeddings {
    /// Loads the embeddings from the directory written by `training/train.py`.
    pub fn load(directory: &Path) -> anyhow::Result<Embeddings> {
        let meta_path = directory.join("meta.json");
        let meta: Meta = serde_json::from_str(
            &fs::read_to_string(&meta_path).with_context(|| format!("Could not read {}.", meta_path.display()))?
        ).with_context(|| format!("{} is malformed.", meta_path.display()))?;

        if meta.dim != DIMENSIONS {
            bail!("The embeddings have {} dimensions, but we expected {DIMENSIONS}.", meta.dim);
        }

        let vectors_path = directory.join("authors.f16");
        let raw = fs::read(&vectors_path).with_context(|| format!("Could not read {}.", vectors_path.display()))?;

        if raw.len() != meta.authors * DIMENSIONS * 2 {
            bail!("{} should hold {} authors, but its size doesn't match.", vectors_path.display(), meta.authors);
        }

        let vectors = raw
            .chunks_exact(2)
            .map(|bytes| half::f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
            .collect();

        let dids_path = directory.join("authors.txt");
        let dids = fs::read_to_string(&dids_path).with_context(|| format!("Could not read {}.", dids_path.display()))?;

        let rows: HashMap<Box<str>, u32> = dids
            .lines()
            .enumerate()
            .map(|(row, did)| (did.into(), row as u32))
            .collect();

        if rows.len() != meta.authors {
            bail!("{} lists {} authors, but meta.json says there are {}.", dids_path.display(), rows.len(), meta.authors);
        }

        Ok(Embeddings { vectors, rows })
    }

    /// Returns the row of the given author, or `None` if they don't have an embedding.
    pub fn row(&self, did: &str) -> Option<u32> {
        self.rows.get(did).copied()
    }

    pub fn vector(&self, row: u32) -> &Vector {
        let start = row as usize * DIMENSIONS;

        self.vectors[start..start + DIMENSIONS]
            .try_into()
            .expect("Every row has exactly DIMENSIONS values.")
    }

    /// Returns the embedding of the given author, or `None` if they don't have one.
    pub fn of(&self, did: &str) -> Option<&Vector> {
        self.row(did).map(|row| self.vector(row))
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }
}
