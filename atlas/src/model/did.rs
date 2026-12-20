use std::fmt;
use std::sync::LazyLock;

use data_encoding::{Encoding, Specification};

const PLC_PREFIX: &str = "did:plc:";

/// How many bytes a `did:plc` DID takes (24 base32 characters)
const PLC_LENGTH: usize = 15;

static PLC_BASE32: LazyLock<Encoding> = LazyLock::new(|| {
    let mut specification = Specification::new();
    specification.symbols.push_str("abcdefghijklmnopqrstuvwxyz234567");
    specification.encoding().expect("The base32 alphabet of did:plc should be valid.")
});

/// Represents a DID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Did {
    Plc([u8; PLC_LENGTH]),
    Other(Box<str>)
}

/// Borrows a `Did`, or a DID that we haven't stored yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DidRef<'a> {
    Plc([u8; PLC_LENGTH]),
    Other(&'a str)
}

impl<'a> DidRef<'a> {
    pub fn parse(did: &'a str) -> DidRef<'a> {
        match plc_identifier(did) {
            Some(identifier) => DidRef::Plc(identifier),
            None => DidRef::Other(did)
        }
    }
}

impl Did {
    pub fn as_ref(&self) -> DidRef<'_> {
        match self {
            Did::Plc(identifier) => DidRef::Plc(*identifier),
            Did::Other(did) => DidRef::Other(did)
        }
    }
}

/// Returns the identifier of a `did:plc` as bytes, or `None` if it's any other kind of DID.
fn plc_identifier(did: &str) -> Option<[u8; PLC_LENGTH]> {
    let encoded = did.strip_prefix(PLC_PREFIX)?.as_bytes();
    if PLC_BASE32.decode_len(encoded.len()).ok()? != PLC_LENGTH {
        return None;
    }

    let mut identifier = [0; PLC_LENGTH];
    PLC_BASE32.decode_mut(encoded, &mut identifier).ok()?;
    Some(identifier)
}

impl From<&str> for Did {
    fn from(did: &str) -> Did {
        match DidRef::parse(did) {
            DidRef::Plc(identifier) => Did::Plc(identifier),
            DidRef::Other(did) => Did::Other(did.into())
        }
    }
}

impl fmt::Display for Did {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Did::Plc(identifier) => write!(formatter, "{PLC_PREFIX}{}", PLC_BASE32.encode(identifier)),
            Did::Other(did) => formatter.write_str(did)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_plc_as_bytes() {
        let did = Did::from("did:plc:xggvpr6dqlxdit3gjqg3wn6t");

        assert!(matches!(did, Did::Plc(_)));
        assert_eq!(did.to_string(), "did:plc:xggvpr6dqlxdit3gjqg3wn6t");
    }

    #[test]
    fn keeps_everything_else_as_text() {
        let dids = [
            "did:web:example.com",
            "did:plc:XGGVPR6DQLXDIT3GJQG3WN6T",
            "did:plc:xggvpr6dqlxdit3gjqg3wn6",
            "did:plc:xggvpr6dqlxdit3gjqg3wn6tt",
            "did:plc:xggvpr6dqlxdit3gjqg3wn61",
            "did:plc:",
            ""
        ];

        for text in dids {
            let did = Did::from(text);

            assert!(matches!(did, Did::Other(_)), "{text} should be stored as text");
            assert_eq!(DidRef::parse(text), did.as_ref());
            assert_eq!(did.to_string(), text);
        }
    }
}
