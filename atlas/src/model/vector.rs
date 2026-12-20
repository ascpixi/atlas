use super::{Vector, DIMENSIONS};

pub const ZERO: Vector = [0.0; DIMENSIONS];

pub fn dot(a: &Vector, b: &Vector) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn length(vector: &Vector) -> f32 {
    dot(vector, vector).sqrt()
}

/// Scales `vector` to a length of 1. Returns `None` for a zero vector.
pub fn normalized(vector: &Vector) -> Option<Vector> {
    let length = length(vector);
    if length <= f32::EPSILON {
        return None;
    }

    Some(vector.map(|x| x / length))
}

/// Returns the cosine similarity of two vectors, where `unit` must already be normalized.
pub fn cosine_with_unit(unit: &Vector, other: &Vector) -> f32 {
    let length = length(other);
    if length <= f32::EPSILON {
        return 0.0;
    }

    dot(unit, other) / length
}

/// Adds `source * scale` to `target`.
pub fn add_scaled(target: &mut Vector, source: &Vector, scale: f32) {
    for (x, y) in target.iter_mut().zip(source) {
        *x += y * scale;
    }
}

pub fn scale(target: &mut Vector, factor: f32) {
    for x in target.iter_mut() {
        *x *= factor;
    }
}

/// Converts a slice to a vector. Returns `None` if the vector has an invalid length.
pub fn from_slice(values: &[f32]) -> Option<Vector> {
    values.try_into().ok()
}
