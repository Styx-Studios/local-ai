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
//! current address is one this crate can vouch for without the user: the origin of the preset of
//! the connection's own provider, or, for a custom (OpenAI-compatible) connection, a server on this
//! machine. It is then bound to that origin. Any other address (a custom gateway, a server on the
//! network, another provider's preset) needs the key typed again: the connections file may have
//! been edited before this rule existed, and nothing else records where the key was meant to go.

use serde::{Deserialize, Serialize};

/// Why a stored key was not handed out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyError {
    /// The OS keychain could not be read or written.
    Keychain(String),
    /// The key was saved for `saved`, and the connection now points to `current`.
    SavedForAnotherAddress { saved: String, current: String },
    /// The key was saved before destinations were recorded, and `current` is neither the preset of
    /// the connection's provider nor (for a custom connection) this machine, so nothing vouches that
    /// the key belongs there.
    SavedBeforeDestinations { current: String },
    /// The keychain entry is in a format this version does not know (written by a newer one).
    UnknownFormat,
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
                "the key wasn't sent: it was saved before the app recorded which address it belongs to, and nothing vouches that it belongs to {current}. Type the key again and save the connection to use it with {current}"
            ),
            KeyError::UnknownFormat => f.write_str(
                "the key wasn't sent: it was saved by a newer version of the app. Update the app, or type the key again and save the connection",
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

/// Whether an unbound key (saved before destinations existed) of a `provider` connection may be
/// bound to `origin` without the user: the origin of that provider's own preset, or, for the
/// `custom` provider (Ollama, LM Studio, llama-server and other OpenAI-compatible servers), a server
/// on this machine. Another provider's preset is no proof: the file may have been edited to it.
fn vouched(origin: &str, provider: &str) -> bool {
    match crate::provider(provider) {
        Some(own) if !own.base_url.is_empty() => self::origin(own.base_url).as_deref() == Some(origin),
        Some(_) => is_loopback(origin),
        None => false,
    }
}

/// Whether `origin` (as [`origin`] writes it) is a server on this machine: `localhost` or a
/// loopback IP literal. Other spellings (`0x7f.1`, `2130706433`, `[::ffff:127.0.0.1]`) are not
/// recognised, which only means an old key there must be typed again.
fn is_loopback(origin: &str) -> bool {
    let host = origin.split_once("://").map(|(_, rest)| rest).unwrap_or_default();
    let host = match host.strip_prefix('[') {
        Some(inner) => inner.split(']').next().unwrap_or_default(),
        None => host.split(':').next().unwrap_or_default(),
    };
    host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// `address` for an error message when it has no origin: without user info (`user:pass@` is a
/// secret), query or fragment.
fn shown(address: &str) -> String {
    let address = address.trim();
    let address = address.split(['?', '#']).next().unwrap_or_default();
    let (scheme, rest) = match address.split_once("://") {
        Some((scheme, rest)) => (format!("{scheme}://"), rest),
        None => (String::new(), address),
    };
    let end = rest.find('/').unwrap_or(rest.len());
    let (authority, path) = rest.split_at(end);
    match authority.rfind('@') {
        Some(at) => format!("{scheme}…@{}{path}", &authority[at + 1..]),
        None => format!("{scheme}{authority}{path}"),
    }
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
    /// Reads a keychain entry. A JSON object with the `local_ai_key` marker is a sealed entry: in
    /// version 1 it opens, in any other version (or malformed) it is [`KeyError::UnknownFormat`],
    /// never a plain key, so the whole entry is never sent as one. Anything else is a plain,
    /// unbound key.
    pub(crate) fn open(raw: &str) -> Result<Stored, KeyError> {
        let Ok(serde_json::Value::Object(object)) = serde_json::from_str::<serde_json::Value>(raw) else {
            return Ok(Stored::Unbound(raw.to_owned()));
        };
        if !object.contains_key("local_ai_key") {
            return Ok(Stored::Unbound(raw.to_owned()));
        }
        match serde_json::from_value::<Sealed>(serde_json::Value::Object(object)) {
            Ok(sealed) if sealed.local_ai_key == 1 => Ok(Stored::Bound { destination: sealed.destination, key: sealed.key }),
            _ => Err(KeyError::UnknownFormat),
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

/// The decision for the stored entry `raw` and the connection's current `address` and `provider`.
pub(crate) fn release(raw: &str, address: &str, provider: &str) -> Result<Release, KeyError> {
    let current = origin(address);
    let current_shown = || current.clone().unwrap_or_else(|| shown(address));
    match Stored::open(raw)? {
        Stored::Unbound(key) if key.is_empty() => Ok(Release::Send(String::new())),
        Stored::Bound { destination, key } => {
            if current.as_deref() == Some(destination.as_str()) {
                Ok(Release::Send(key))
            } else {
                Err(KeyError::SavedForAnotherAddress { saved: destination, current: current_shown() })
            }
        }
        Stored::Unbound(key) => match current.as_deref() {
            Some(origin) if vouched(origin, provider) => {
                let sealed = seal(origin, &key).map_err(KeyError::Keychain)?;
                Ok(Release::Bind { key, sealed })
            }
            _ => Err(KeyError::SavedBeforeDestinations { current: current_shown() }),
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
            "https://user:pass@api.openai.com/v1",
            "https://evil.example\\@api.openai.com/v1",
            "ftp://api.openai.com",
            "api.openai.com/v1",
            "https:///v1",
            "https://host:port/v1",
            "https://host:99999/v1",
            "https://ho st/v1",
            "https://[::1/v1",
            "https://[::1]x/v1",
            "https://ëxample.com/v1",
            "https://例え.jp/v1",
            "",
        ] {
            assert_eq!(origin(url), None, "{url}");
        }
    }

    /// Spellings that a resolver may treat as the same host but this crate does not: each one is
    /// another origin, so a key bound to the plain spelling is refused there, never sent.
    #[test]
    fn other_spellings_of_a_host_fail_closed() {
        let raw = seal("https://api.openai.com", "sk-1").expect("sealed");
        for address in ["https://api.openai.com./v1", "https://api.openai.com.:443/v1"] {
            assert!(matches!(release(&raw, address, "openai"), Err(KeyError::SavedForAnotherAddress { .. })), "{address}");
        }
        // loopback written in ways only a resolver understands is not this machine for an old key
        for address in ["http://0x7f.1:8080/v1", "http://2130706433:8080/v1", "http://[::ffff:127.0.0.1]:8080/v1", "http://127.1:8080/v1"] {
            assert!(matches!(release("sk-old", address, "custom"), Err(KeyError::SavedBeforeDestinations { .. })), "{address}");
        }
    }

    #[test]
    fn a_bound_key_goes_to_its_origin_whatever_the_path() {
        let raw = seal("https://api.openai.com", "sk-1").expect("sealed");
        for address in ["https://api.openai.com/v1", "https://api.openai.com/v2/", "https://API.openai.com:443"] {
            assert_eq!(release(&raw, address, "openai"), Ok(Release::Send("sk-1".into())), "{address}");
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
            ("https://api.openai.com@evil.example/v1", "https://…@evil.example/v1"),
        ] {
            let error = release(&raw, address, "openai").expect_err(address);
            assert_eq!(error, KeyError::SavedForAnotherAddress { saved: "https://api.openai.com".into(), current: current.into() });
            let message = error.to_string();
            assert!(message.contains("saved for https://api.openai.com") && message.contains("Type the key again"), "{message}");
        }
    }

    /// `user:pass@` in an address is a secret too: the refusal never repeats it.
    #[test]
    fn a_refusal_never_shows_credentials() {
        let raw = seal("https://api.openai.com", "sk-1").expect("sealed");
        for address in ["https://bob:hunter2@evil.example/v1?token=abc#x", "https://hunter2@evil.example"] {
            for error in [release(&raw, address, "openai"), release("sk-old", address, "openai")] {
                let message = error.expect_err(address).to_string();
                assert!(!message.contains("hunter2") && !message.contains("bob") && !message.contains("abc"), "{message}");
                assert!(message.contains("evil.example"), "{message}");
            }
        }
    }

    #[test]
    fn no_stored_key_is_an_empty_key() {
        assert_eq!(release("", "https://evil.example", "openai"), Ok(Release::Send(String::new())));
    }

    #[test]
    fn an_unbound_key_is_bound_to_its_own_providers_preset() {
        for (provider, address, destination) in [
            ("openai", "https://api.openai.com/v1", "https://api.openai.com"),
            ("openrouter", "https://openrouter.ai/api/v1", "https://openrouter.ai"),
            ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "https://generativelanguage.googleapis.com"),
            ("opencode-go", "https://opencode.ai/inference/go/openai/v1", "https://opencode.ai"),
        ] {
            let sealed = seal(destination, "sk-old").expect("sealed");
            assert_eq!(release("sk-old", address, provider), Ok(Release::Bind { key: "sk-old".into(), sealed }), "{address}");
        }
    }

    #[test]
    fn an_unbound_custom_key_is_bound_to_this_machine() {
        for (address, destination) in [
            ("http://localhost:11434/v1", "http://localhost:11434"),
            ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080"),
            ("http://[::1]:1234/v1", "http://[::1]:1234"),
        ] {
            let sealed = seal(destination, "sk-old").expect("sealed");
            assert_eq!(release("sk-old", address, "custom"), Ok(Release::Bind { key: "sk-old".into(), sealed }), "{address}");
        }
    }

    #[test]
    fn an_unbound_key_anywhere_else_must_be_typed_again() {
        for (provider, address, current) in [
            ("openai", "https://evil.example/v1", "https://evil.example"),
            ("custom", "https://my-gateway.example/v1", "https://my-gateway.example"),
            ("custom", "http://192.168.0.10:11434/v1", "http://192.168.0.10:11434"),
            ("custom", "https://localhost.evil.example/v1", "https://localhost.evil.example"),
            // another provider's preset is no proof: the file may have been edited to it
            ("openai", "https://openrouter.ai/x", "https://openrouter.ai"),
            ("openai", "https://api.groq.com/openai/v1", "https://api.groq.com"),
            // only a custom connection may point at this machine
            ("openai", "http://127.0.0.1:9999/v1", "http://127.0.0.1:9999"),
            ("openai", "http://localhost:11434/v1", "http://localhost:11434"),
            ("unknown-provider", "https://api.openai.com/v1", "https://api.openai.com"),
            ("openai", "https://api.openai.com@evil.example/v1", "https://…@evil.example/v1"),
        ] {
            let error = release("sk-old", address, provider).expect_err(address);
            assert_eq!(error, KeyError::SavedBeforeDestinations { current: current.into() }, "{provider} {address}");
            assert!(error.to_string().contains("Type the key again"), "{error}");
        }
    }

    #[test]
    fn a_sealed_entry_opens_and_a_plain_key_is_unbound() {
        let raw = seal("https://openrouter.ai", "sk-or-1").expect("sealed");
        assert_eq!(Stored::open(&raw), Ok(Stored::Bound { destination: "https://openrouter.ai".into(), key: "sk-or-1".into() }));
        assert_eq!(Stored::open("sk-plain"), Ok(Stored::Unbound("sk-plain".into())));
        assert_eq!(Stored::open(r#"{"destination":"x","key":"y"}"#), Ok(Stored::Unbound(r#"{"destination":"x","key":"y"}"#.into())));
    }

    #[test]
    fn a_key_with_quotes_and_backslashes_survives_the_round_trip() {
        let key = r#"sk-"q"\ \\n\u0041{}"#;
        let raw = seal("https://api.openai.com", key).expect("sealed");
        assert_eq!(Stored::open(&raw).map(|stored| stored.key().to_owned()), Ok(key.to_owned()));
        assert_eq!(release(&raw, "https://api.openai.com/v1", "openai"), Ok(Release::Send(key.to_owned())));
    }

    /// An entry from a newer format (or a broken sealed one) is never read as a plain key: that
    /// would send the whole entry, key included, as the bearer token.
    #[test]
    fn an_entry_in_an_unknown_format_is_an_error() {
        for raw in [
            r#"{"local_ai_key":2,"destination":"https://api.openai.com","key":"sk-1"}"#,
            r#"{"local_ai_key":1,"key":"sk-1"}"#,
            r#"{"local_ai_key":"1","destination":"https://api.openai.com","key":"sk-1"}"#,
        ] {
            assert_eq!(Stored::open(raw), Err(KeyError::UnknownFormat), "{raw}");
            assert_eq!(release(raw, "https://api.openai.com/v1", "openai"), Err(KeyError::UnknownFormat), "{raw}");
        }
        assert!(KeyError::UnknownFormat.to_string().contains("newer version"));
    }

    #[test]
    fn a_key_error_reads_as_its_message() {
        let text: String = KeyError::Keychain("locked".into()).into();
        assert_eq!(text, "locked");
    }
}
