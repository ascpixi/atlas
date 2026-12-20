use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use half::f16;
use serde::de::Error;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub fn serialize<S: Serializer, const N: usize>(
    vector: &Option<Box<[f32; N]>>,
    serializer: S
) -> Result<S::Ok, S::Error> {
    let encoded = vector.as_ref().map(|vector| {
        let bytes: Vec<_> = vector.iter().flat_map(|&value| f16::from_f32(value).to_le_bytes()).collect();
        STANDARD.encode(bytes)
    });

    encoded.serialize(serializer)
}

pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
    deserializer: D
) -> Result<Option<Box<[f32; N]>>, D::Error> {
    let Some(encoded) = Option::<String>::deserialize(deserializer)? else {
        return Ok(None);
    };

    let bytes = STANDARD.decode(encoded).map_err(D::Error::custom)?;
    let values: Vec<_> = bytes
        .chunks_exact(2)
        .map(|bytes| f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
        .collect();

    values.try_into().map(Some).map_err(|values: Vec<f32>| {
        D::Error::custom(format!("a vector has {} dimensions, but we expected {N}", values.len()))
    })
}
