// See https://atproto.com/specs/tid

const ALPHABET: &[u8; 32] = b"234567abcdefghijklmnopqrstuvwxyz";
const LENGTH: usize = 13;

/// Decodes a TID. Returns `None` if `text` isn't a valid one.
pub fn decode(text: &str) -> Option<u64> {
    let bytes = text.as_bytes();
    if bytes.len() != LENGTH {
        return None;
    }

    let mut value = 0u64;
    for (index, byte) in bytes.iter().enumerate() {
        let digit = ALPHABET.iter().position(|candidate| candidate == byte)? as u64;

        // 13 characters can store 65 bits, but we only have 64, and the highest one is always zero
        if index == 0 && digit >= 16 {
            return None;
        }

        value = (value << 5) | digit;
    }

    Some(value)
}

/// Encodes a TID to its text form.
pub fn encode(value: u64) -> String {
    let mut text = [0u8; LENGTH];

    for (index, character) in text.iter_mut().rev().enumerate() {
        *character = ALPHABET[((value >> (5 * index)) & 31) as usize];
    }

    String::from_utf8(text.to_vec()).expect("The TID alphabet is ASCII.")
}

/// Returns when the given TID was created, as a Unix timestamp in microseconds.
pub fn timestamp_us(value: u64) -> u64 {
    value >> 10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        for text in ["3jzfcijpj2z2a", "2222222222222", "3lbvzxqcl6c2k"] {
            assert_eq!(encode(decode(text).unwrap()), text);
        }
    }

    #[test]
    fn rejects_non_tids() {
        assert_eq!(decode("self"), None);
        assert_eq!(decode("zzzzzzzzzzzzz"), None);
        assert_eq!(decode("3jzfcijpj2z2A"), None);
    }

    #[test]
    fn reads_the_timestamp() {
        let created_us = 1_797_600_000_123_456;
        let text = encode((created_us << 10) | 17);
        assert_eq!(timestamp_us(decode(&text).unwrap()), created_us);
    }
}
