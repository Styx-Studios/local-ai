//! Where a stored key may go.
//!
//! A key is stored together with its **destination**: the origin (scheme, host and port) of the
//! address the connection had when the user typed the key. Before a key leaves the keychain, the
//! connection's current address must have that same origin; otherwise the key is refused with a
//! [`KeyError`]. The connections file holds no secret and anyone can edit it, so an address changed
//! by hand (or by another program) never receives a key that was given to another host.
//!
//! The path below the origin is free: `https://host/v1` and `https://host/v2` are the same
//! destination, since the same server receives both.
//!
//! Keys saved before destinations were recorded are *unbound*. One is released only when the
//! current address is one this crate can vouch for without the user: the origin of a built-in
//! provider preset, or a server on this machine. It is then bound to that origin. Any other address
//! (a custom gateway, a server on the network) needs the key typed again: the connections file may
//! have been edited before this rule existed, and nothing else records where the key was meant to go.

use serde::{Deserialize, Serialize};

/// Why a stored key was not handed out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyError {
    /// The OS keychain could not be read or written.
    Keychain(String),
    /// The key was saved for `saved`, and the connection now points to `current`.
    SavedForAnotherAddress { saved: String, current: String },
    /// The key was saved before destinations were recorded, and `current` is neither a built-in
    /// provider nor this machine, so nothing vouches that the key belongs there.
    SavedBeforeDestinations { current: String },
}

impl std::fmt::Display for KeyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KeyError::Keychain(error) => f.write_str(error),
            KeyError::SavedForAnotherAddress { saved, current } => write!(
                f,
                "the key wasn't sent: it was saved for {saved}, and this connection now points to {current}. Type the key again and save the connection to use it with {current}"
            ),
            KeyError::SavedBeforeDestinations { current } => write!(
                f,
                "the key wasn't sent: it was saved before the app recorded which address it belongs to, and {current} is neither a built-in provider nor this machine. Type the key again and save the connection to use it with {current}"
            ),
        }
    }
}

impl std::error::Error for KeyError {}

/// The crate's other calls report errors as text; `?` turns a [`KeyError`] into its message.
impl From<KeyError> for String {
    fn from(error: KeyError) -> String {
        error.to_string()
    }
}

/// The origin of `url`: `scheme://host[:port]`, lowercased, without a default port (443 for
/// `https`, 80 for `http`), path, query or fragment. `None` for anything that is not a plain
/// `http://` or `https://` address: another scheme, user info (`user@host` hides the real host),
/// a backslash, an empty host or a host with characters a provider address never has.
pub fn origin(url: &str) -> Option<String> {
    let (scheme, rest) = url.trim().split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "https" => 443,
        "http" => 80,
        _ => return None,
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains(['@', '\\']) {
        return None;
    }
    let (host, port) = if let Some(inner) = authority.strip_prefix('[') {
        let (address, after) = inner.split_once(']')?;
        let address: std::net::Ipv6Addr = address.parse().ok()?;
        (format!("[{address}]"), port_of(after)?)
    } else {
        let (host, port) = match authority.split_once(':') {
            Some((host, port)) => (host, port_of(&format!(":{port}"))?),
            None => (authority, None),
        };
        let valid = !host.is_empty() && host.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
        if !valid {
            return None;
        }
        (host.to_ascii_lowercase(), port)
    };
    Some(match port {
        Some(port) if port != default_port => format!("{scheme}://{host}:{port}"),
        _ => format!("{scheme}://{host}"),
    })
}

/// The port after a host: `""` or `":"` is none (the default), `":<digits>"` is that port, anything
/// else is not an address. The outer `Option` is the parse, the inner one the port.
fn port_of(after: &str) -> Option<Option<u16>> {
    match after {
        "" | ":" => Some(None),
        _ => {
            let digits = after.strip_prefix(':')?;
            if !digits.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            digits.parse().ok().map(Some)
        }
    }
}

/// Whether an unbound key (saved before destinations existed) may be bound to `origin` without the
/// user: the origin of a built-in provider preset, or a server on this machine.
fn vouched(origin: &str) -> bool {
    let preset = crate::PROVIDERS.iter().any(|p| self::origin(p.base_url).as_deref() == Some(origin));
    let host = origin.split_once("://").map(|(_, rest)| rest).unwrap_or_default();
    let host = match host.strip_prefix('[') {
        Some(inner) => inner.split(']').next().unwrap_or_default(),
        None => host.split(':').next().unwrap_or_default(),
    };
    let local = host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback());
    preset || local
}

/// What the keychain entry holds: the key and the origin it was given for.
#[derive(Serialize, Deserialize)]
struct Sealed {
    /// The format's marker and version: a plain API key is never a JSON object with this field.
    local_ai_key: u32,
    destination: String,
    key: String,
}

/// The keychain text for `key` bound to `destination` (an [`origin`]).
pub(crate) fn seal(destination: &str, key: &str) -> Result<String, String> {
    serde_json::to_string(&Sealed { local_ai_key: 1, destination: destination.to_owned(), key: key.to_owned() }).map_err(|e| e.to_string())
}

/// A keychain entry, read back.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Stored {
    /// A key with the origin it was given for.
    Bound { destination: String, key: String },
    /// A key with no destination: saved before destinations were recorded, or copied from an older
    /// keychain service ([`crate::Connection::import_key`]).
    Unbound(String),
}

impl Stored {
    pub(crate) fn open(raw: &str) -> Stored {
        match serde_json::from_str::<Sealed>(raw) {
            Ok(sealed) if sealed.local_ai_key == 1 => Stored::Bound { destination: sealed.destination, key: sealed.key },
            _ => Stored::Unbound(raw.to_owned()),
        }
    }

    pub(crate) fn key(&self) -> &str {
        match self {
            Stored::Bound { key, .. } | Stored::Unbound(key) => key,
        }
    }
}

/// What to do with a stored key before a request to `address`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Release {
    /// Send this key (empty: no key is stored).
    Send(String),
    /// Bind the unbound key to the current origin (write `sealed` back), then send it.
    Bind { key: String, sealed: String },
}

/// The decision for the stored entry `raw` and the connection's current `address`.
pub(crate) fn release(raw: &str, address: &str) -> Result<Release, KeyError> {
    let current = origin(address);
    let shown = || current.clone().unwrap_or_else(|| address.trim().to_owned());
    match Stored::open(raw) {
        Stored::Unbound(key) if key.is_empty() => Ok(Release::Send(String::new())),
        Stored::Bound { destination, key } => {
            if current.as_deref() == Some(destination.as_str()) {
                Ok(Release::Send(key))
            } else {
                Err(KeyError::SavedForAnotherAddress { saved: destination, current: shown() })
            }
        }
        Stored::Unbound(key) => match current.as_deref() {
            Some(origin) if vouched(origin) => {
                let sealed = seal(origin, &key).map_err(KeyError::Keychain)?;
                Ok(Release::Bind { key, sealed })
            }
            _ => Err(KeyError::SavedBeforeDestinations { current: shown() }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_origin_is_scheme_host_and_a_non_default_port() {
        assert_eq!(origin("https://api.openai.com/v1").as_deref(), Some("https://api.openai.com"));
        assert_eq!(origin(" HTTPS://API.OpenAI.com:443/v1/ ").as_deref(), Some("https://api.openai.com"));
        assert_eq!(origin("http://localhost:11434/v1").as_deref(), Some("http://localhost:11434"));
        assert_eq!(origin("http://localhost:80").as_deref(), Some("http://localhost"));
        assert_eq!(origin("https://host:8443?x#y").as_deref(), Some("https://host:8443"));
        assert_eq!(origin("http://[::1]:8080/v1").as_deref(), Some("http://[::1]:8080"));
        assert_eq!(origin("https://[0:0:0:0:0:0:0:1]/v1").as_deref(), Some("https://[::1]"));
    }

    #[test]
    fn an_address_that_hides_its_host_has_no_origin() {
        for url in [
            "https://api.openai.com@evil.example/v1",
            "https://evil.example\\@api.openai.com/v1",
            "ftp://api.openai.com",
            "api.openai.com/v1",
            "https:///v1",
            "https://host:port/v1",
            "https://host:99999/v1",
            "https://ho st/v1",
            "https://[::1/v1",
            "https://[::1]x/v1",
            "",
        ] {
            assert_eq!(origin(url), None, "{url}");
        }
    }

    #[test]
    fn a_bound_key_goes_to_its_origin_whatever_the_path() {
        let raw = seal("https://api.openai.com", "sk-1").expect("sealed");
        for address in ["https://api.openai.com/v1", "https://api.openai.com/v2/", "https://API.openai.com:443"] {
            assert_eq!(release(&raw, address), Ok(Release::Send("sk-1".into())), "{address}");
        }
    }

    #[test]
    fn a_bound_key_is_refused_anywhere_else() {
        let raw = seal("https://api.openai.com", "sk-1").expect("sealed");
        for (address, current) in [
            ("https://evil.example/v1", "https://evil.example"),
            ("http://api.openai.com/v1", "http://api.openai.com"),
            ("https://api.openai.com:8443/v1", "https://api.openai.com:8443"),
            ("https://api.openai.com.evil.example/v1", "https://api.openai.com.evil.example"),
            ("https://api.openai.com@evil.example/v1", "https://api.openai.com@evil.example/v1"),
        ] {
            let error = release(&raw, address).expect_err(address);
            assert_eq!(error, KeyError::SavedForAnotherAddress { saved: "https://api.openai.com".into(), current: current.into() });
            let message = error.to_string();
            assert!(message.contains("saved for https://api.openai.com") && message.contains("Type the key again"), "{message}");
        }
    }

    #[test]
    fn no_stored_key_is_an_empty_key() {
        assert_eq!(release("", "https://evil.example"), Ok(Release::Send(String::new())));
    }

    #[test]
    fn an_unbound_key_on_a_preset_or_this_machine_is_bound_there() {
        for (address, destination) in [
            ("https://api.openai.com/v1", "https://api.openai.com"),
            ("https://openrouter.ai/api/v1", "https://openrouter.ai"),
            ("https://generativelanguage.googleapis.com/v1beta/openai", "https://generativelanguage.googleapis.com"),
            ("http://localhost:11434/v1", "http://localhost:11434"),
            ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080"),
            ("http://[::1]:1234/v1", "http://[::1]:1234"),
        ] {
            let sealed = seal(destination, "sk-old").expect("sealed");
            assert_eq!(release("sk-old", address), Ok(Release::Bind { key: "sk-old".into(), sealed }), "{address}");
        }
    }

    #[test]
    fn an_unbound_key_anywhere_else_must_be_typed_again() {
        for (address, current) in [
            ("https://evil.example/v1", "https://evil.example"),
            ("https://my-gateway.example/v1", "https://my-gateway.example"),
            ("http://192.168.0.10:11434/v1", "http://192.168.0.10:11434"),
            ("https://localhost.evil.example/v1", "https://localhost.evil.example"),
            ("https://api.openai.com@evil.example/v1", "https://api.openai.com@evil.example/v1"),
        ] {
            let error = release("sk-old", address).expect_err(address);
            assert_eq!(error, KeyError::SavedBeforeDestinations { current: current.into() });
            assert!(error.to_string().contains("Type the key again"), "{error}");
        }
    }

    #[test]
    fn a_sealed_entry_opens_and_a_plain_key_is_unbound() {
        let raw = seal("https://openrouter.ai", "sk-or-1").expect("sealed");
        assert_eq!(Stored::open(&raw), Stored::Bound { destination: "https://openrouter.ai".into(), key: "sk-or-1".into() });
        assert_eq!(Stored::open("sk-plain"), Stored::Unbound("sk-plain".into()));
        assert_eq!(Stored::open(r#"{"destination":"x","key":"y"}"#), Stored::Unbound(r#"{"destination":"x","key":"y"}"#.into()));
    }

    #[test]
    fn a_key_error_reads_as_its_message() {
        let text: String = KeyError::Keychain("locked".into()).into();
        assert_eq!(text, "locked");
    }
}
