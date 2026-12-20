use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use k256::ecdsa::signature::Verifier as _;
use parking_lot::Mutex;
use serde::Deserialize;

use crate::atproto::AtprotoClient;

/// How long to use a signing key for before we download it again.
const KEY_DURATION: Duration = Duration::from_secs(60 * 60);

/// If a signature is wrong, the account might've changed its key. We only check for this if the key is at least this old.
const MIN_KEY_REFRESH_AGE: Duration = Duration::from_secs(60);

/// How many signing keys to remember before we forget all of them.
const MAX_KEYS: usize = 100_000;

/// How long a token can be used for after it expires, as clocks can be a bit off.
const EXPIRATION_LEEWAY_SECONDS: i64 = 30;

// Public keys start with their type. See https://atproto.com/specs/cryptography.
const SECP256K1_PREFIX: [u8; 2] = [0xe7, 0x01];
const P256_PREFIX: [u8; 2] = [0x80, 0x24];

#[derive(Clone)]
enum PublicKey {
    Secp256k1(k256::ecdsa::VerifyingKey),
    P256(p256::ecdsa::VerifyingKey)
}

impl PublicKey {
    /// Parses a key from a DID document, e.g. `zQ3shXjHeiBuRCKmM36cuYnm7YEMzhGnCmCyW92sRJ9pribSF`.
    fn parse(text: &str) -> anyhow::Result<PublicKey> {
        let encoded = text.strip_prefix('z').context("The key is not encoded as base58.")?;
        let bytes = bs58::decode(encoded).into_vec().context("The key is not valid base58.")?;

        if let Some(point) = bytes.strip_prefix(&SECP256K1_PREFIX) {
            return k256::ecdsa::VerifyingKey::from_sec1_bytes(point)
                .map(PublicKey::Secp256k1)
                .map_err(|_| anyhow!("The secp256k1 key is malformed."));
        }

        if let Some(point) = bytes.strip_prefix(&P256_PREFIX) {
            return p256::ecdsa::VerifyingKey::from_sec1_bytes(point)
                .map(PublicKey::P256)
                .map_err(|_| anyhow!("The P-256 key is malformed."));
        }

        bail!("The type of the key is not supported (only secp256k1 and P-256 are).")
    }

    fn has_signed(&self, algorithm: &str, message: &[u8], signature: &[u8]) -> bool {
        match (self, algorithm) {
            (PublicKey::Secp256k1(key), "ES256K") => k256::ecdsa::Signature::from_slice(signature)
                .is_ok_and(|signature| key.verify(message, &signature).is_ok()),

            (PublicKey::P256(key), "ES256") => p256::ecdsa::Signature::from_slice(signature)
                .is_ok_and(|signature| key.verify(message, &signature).is_ok()),

            _ => false
        }
    }
}

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "alg")]
    algorithm: String
}

#[derive(Deserialize)]
struct Claims {
    /// The DID of the account that sent the request.
    #[serde(rename = "iss")]
    issuer: String,

    /// The DID of the server that the token is for.
    #[serde(rename = "aud")]
    audience: String,

    /// When the token expires, as a Unix timestamp in seconds.
    #[serde(rename = "exp")]
    expires_at: i64,

    /// The XRPC method that the token is for. Do note that not all PDSes include this.
    #[serde(rename = "lxm")]
    method: Option<String>
}

/// Represents a token sent by a PDS on behalf of one of its users. The signature is NOT verified when
/// parsing. See https://atproto.com/specs/xrpc#inter-service-authentication-jwt.
struct Token<'a> {
    algorithm: String,
    claims: Claims,
    signed_text: &'a str,
    signature: Vec<u8>
}

impl<'a> Token<'a> {
    fn parse(text: &'a str) -> anyhow::Result<Token<'a>> {
        let (signed_text, signature) = text.rsplit_once('.').context("The token is not a JWT.")?;
        let (header, claims) = signed_text.split_once('.').context("The token is not a JWT.")?;

        let decode = |part: &str| URL_SAFE_NO_PAD.decode(part).context("The token is not valid base64.");
        let header: Header = serde_json::from_slice(&decode(header)?).context("The header of the token is malformed.")?;
        let claims: Claims = serde_json::from_slice(&decode(claims)?).context("The claims of the token are malformed.")?;

        Ok(Token {
            algorithm: header.algorithm,
            claims,
            signed_text,
            signature: decode(signature)?
        })
    }

    fn check_claims(&self, service_did: &str, method: &str, now_seconds: i64) -> anyhow::Result<()> {
        // This can also include the name of the service, e.g. `did:web:atlas.example.com#bsky_fg`.
        let audience = self.claims.audience.split('#').next().unwrap_or_default();
        if audience != service_did {
            bail!("The token is for a different server ({audience}).");
        }

        if self.claims.expires_at < now_seconds - EXPIRATION_LEEWAY_SECONDS {
            bail!("The token has expired.");
        }

        if self.claims.method.as_deref().is_some_and(|token_method| token_method != method) {
            bail!("The token is for a different method.");
        }

        Ok(())
    }

    fn is_signed_by(&self, key: &PublicKey) -> bool {
        key.has_signed(&self.algorithm, self.signed_text.as_bytes(), &self.signature)
    }
}

#[derive(Clone)]
struct CachedKey {
    key: PublicKey,
    downloaded_at: Instant
}

/// Verifies who sent a request.
#[derive(Default)]
pub struct Verifier {
    /// The signing keys of accounts, by their DID.
    keys: Mutex<HashMap<String, CachedKey>>
}

impl Verifier {
    /// Returns the DID of the account that sent the token, or an error if the token isn't valid for
    /// the given server and XRPC method.
    pub async fn verify(
        &self,
        client: &AtprotoClient,
        token: &str,
        service_did: &str,
        method: &str
    ) -> anyhow::Result<String> {
        let token = Token::parse(token)?;
        token.check_claims(service_did, method, chrono::Utc::now().timestamp())?;

        let did = &token.claims.issuer;
        let cached = self.keys.lock().get(did).cloned();

        if let Some(cached) = cached.filter(|cached| cached.downloaded_at.elapsed() < KEY_DURATION) {
            if token.is_signed_by(&cached.key) {
                return Ok(did.clone());
            }

            if cached.downloaded_at.elapsed() < MIN_KEY_REFRESH_AGE {
                bail!("The token is not signed by {did}.");
            }
        }

        let key = self.download_key(client, did).await?;
        if !token.is_signed_by(&key) {
            bail!("The token is not signed by {did}.");
        }

        Ok(did.clone())
    }

    async fn download_key(&self, client: &AtprotoClient, did: &str) -> anyhow::Result<PublicKey> {
        let document = client.resolve_did(did).await?;
        let key = document.signing_key()
            .with_context(|| format!("The DID document of {did} does not have a signing key."))?;

        let key = PublicKey::parse(key)?;
        let mut keys = self.keys.lock();

        if keys.len() >= MAX_KEYS {
            keys.clear();
        }

        keys.insert(did.to_string(), CachedKey { key: key.clone(), downloaded_at: Instant::now() });
        Ok(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use k256::ecdsa::signature::Signer;
    use serde_json::{json, Value};

    const SERVICE: &str = "did:web:atlas.ascpixi.dev";
    const METHOD: &str = "app.bsky.feed.getFeedSkeleton";

    fn private_key() -> k256::ecdsa::SigningKey {
        k256::ecdsa::SigningKey::from_slice(&[7; 32]).unwrap()
    }

    fn public_key() -> PublicKey {
        PublicKey::Secp256k1(*private_key().verifying_key())
    }

    fn create_token(claims: Value) -> String {
        let header = URL_SAFE_NO_PAD.encode(json!({ "alg": "ES256K" }).to_string());
        let claims = URL_SAFE_NO_PAD.encode(claims.to_string());
        let signed_text = format!("{header}.{claims}");

        let signature: k256::ecdsa::Signature = private_key().sign(signed_text.as_bytes());
        format!("{signed_text}.{}", URL_SAFE_NO_PAD.encode(signature.to_bytes()))
    }

    #[test]
    fn accepts_valid_tokens() {
        let text = create_token(json!({ "iss": "did:plc:alice", "aud": SERVICE, "exp": 2000, "lxm": METHOD }));
        let token = Token::parse(&text).unwrap();

        assert!(token.check_claims(SERVICE, METHOD, 1000).is_ok());
        assert!(token.is_signed_by(&public_key()));
    }

    #[test]
    fn rejects_tokens_for_something_else() {
        let claims = [
            json!({ "iss": "did:plc:alice", "aud": "did:web:example.com", "exp": 2000 }),
            json!({ "iss": "did:plc:alice", "aud": SERVICE, "exp": 500 }),
            json!({ "iss": "did:plc:alice", "aud": SERVICE, "exp": 2000, "lxm": "app.bsky.feed.sendInteractions" })
        ];

        for claims in claims {
            let text = create_token(claims);
            assert!(Token::parse(&text).unwrap().check_claims(SERVICE, METHOD, 1000).is_err());
        }
    }

    #[test]
    fn rejects_forged_tokens() {
        let alice = create_token(json!({ "iss": "did:plc:alice", "aud": SERVICE, "exp": 2000 }));
        let bob = create_token(json!({ "iss": "did:plc:bob", "aud": SERVICE, "exp": 2000 }));

        let (_, alice_signature) = alice.rsplit_once('.').unwrap();
        let (bob_text, _) = bob.rsplit_once('.').unwrap();
        let forged = format!("{bob_text}.{alice_signature}");

        assert!(!Token::parse(&forged).unwrap().is_signed_by(&public_key()));
    }
}
