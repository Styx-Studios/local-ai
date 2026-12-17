//! BYOK AI for the Local suite: the user's own keys, one OpenAI-compatible client for every
//! provider.
//!
//! Nothing here talks to a server: there is none. A connection is a provider preset (base URL),
//! a model name the picker fetches from the provider's own `/models`, and a secret the OS
//! keychain holds. Chat, vision and the models call all speak the OpenAI wire format, which
//! Gemini, Groq, OpenRouter and the OpenCode gateways also serve.
//!
//! Each suite app carries its own identity ([`App`]): the config folder its connections file
//! lives in, the keychain service its keys are grouped under, and the project URL the OpenRouter
//! headers advertise. Nothing else differs between apps.
//!
//! Requests go out through one shared `ureq::Agent` whose TLS provider is `rustls-rustcrypto`
//! (pure Rust): no C/asm crypto backend is compiled into the BYOK path.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub mod destination;
pub mod extract;
pub mod lang;
pub mod store;

pub use destination::KeyError;
use destination::{Release, Stored};

/// How long a request may spend resolving DNS, and then connecting. A provider that is down or a
/// name that does not resolve must fail fast, not leave a worker thread waiting.
const RESOLVE_TIMEOUT: Duration = Duration::from_secs(10);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// How long the request may spend sending and waiting for the response headers.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);
/// Total budget for reading the body. An SSE stream that never sends `[DONE]` and never closes
/// would otherwise block the reader forever; two minutes is long enough for a slow model and short
/// enough that a stuck stream ends with a visible error instead of a silent wait.
const BODY_TIMEOUT: Duration = Duration::from_secs(120);

/// The one crypto provider this crate uses: `rustls-rustcrypto`, pure Rust, so no C/asm TLS
/// backend (ring, aws-lc-rs, CNG) is ever compiled or loaded through the BYOK path.
fn pure_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls_rustcrypto::provider())
}

/// The one HTTP agent every request shares: ureq is built without a default provider, so this
/// agent carries the pure one explicitly. A handshake it cannot complete surfaces as an error to
/// the caller; nothing falls back to another provider.
///
/// Every phase has a deadline: without them a provider that goes quiet mid-stream leaves the
/// caller blocked until the TCP connection times out (which may be never), and the UI shows a
/// spinner forever. The deadlines turn that into an ordinary error the app can show.
fn agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        let tls = ureq::tls::TlsConfig::builder()
            .unversioned_rustls_crypto_provider(pure_provider())
            .build();
        ureq::Agent::config_builder()
            .tls_config(tls)
            // A non-2xx is a response, not a transport failure: the body carries the provider's
            // own message ("invalid api key", "model not found"), which is the only useful thing
            // to show. Without this, `send` errors with "http status: 401" and the body is lost.
            .http_status_as_error(false)
            .timeout_resolve(Some(RESOLVE_TIMEOUT))
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_send_request(Some(REQUEST_TIMEOUT))
            .timeout_recv_response(Some(RESPONSE_TIMEOUT))
            .timeout_recv_body(Some(BODY_TIMEOUT))
            // A redirect is never followed: ureq drops only `Authorization` when the host changes,
            // so a key sent in another header (`x-goog-api-key`) would go to wherever it points.
            .max_redirects(0)
            .build()
            .new_agent()
    })
}

/// Refuses to send `key` in clear text: with a key, the address must be `https://`, or `http://`
/// on this machine (a local server). A server on the network reached over plain `http://` works
/// only without a key.
fn guard_key(url: &str, key: &str) -> Result<(), String> {
    if url.starts_with("https://") {
        return Ok(());
    }
    let Some(rest) = url.strip_prefix("http://") else {
        return Err("the base URL must start with https:// or http://".into());
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    // `user@host` would let `localhost@elsewhere` pass for a local address.
    let host = if authority.starts_with('[') {
        authority.split(']').next().map(|h| &h[1..])
    } else if authority.contains('@') {
        None
    } else {
        authority.split(':').next()
    };
    let local = host.is_some_and(|h| h.eq_ignore_ascii_case("localhost") || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()));
    if key.is_empty() || local {
        Ok(())
    } else {
        Err(format!("the key wasn't sent: {authority} is reached over plain http://, where anyone on the way could read it. Use https://, or a server on this machine"))
    }
}

/// The identity of the app consuming this crate: where its connections file lives, where its
/// keys are grouped in the OS keychain, and what OpenRouter should see as referer.
pub struct App {
    /// Folder under the user's data dir and keychain service name, e.g. `"LocalPDF"`.
    pub id: &'static str,
    /// Project URL advertised to OpenRouter (`HTTP-Referer`), e.g.
    /// `"https://github.com/Anon5T4R/local-pdf"`.
    pub url: &'static str,
}

/// The providers the connections panel offers. All serve the OpenAI wire format; the base URL
/// is editable, so a preset is only a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Provider {
    pub id: &'static str,
    pub label: &'static str,
    pub base_url: &'static str,
    /// Whether the provider is known to serve vision (`image_url`) requests; only a hint for
    /// an OCR button's tooltip. Any provider may work: the model decides.
    pub vision: bool,
}

pub const PROVIDERS: &[Provider] = &[
    Provider {
        id: "gemini",
        label: "Google Gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        vision: true,
    },
    Provider {
        id: "openai",
        label: "OpenAI (GPT)",
        base_url: "https://api.openai.com/v1",
        vision: true,
    },
    Provider {
        id: "groq",
        label: "Groq",
        base_url: "https://api.groq.com/openai/v1",
        vision: true,
    },
    Provider {
        id: "openrouter",
        label: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
        vision: true,
    },
    Provider {
        id: "opencode-zen",
        label: "OpenCode Zen",
        base_url: "https://opencode.ai/zen/v1",
        vision: false,
    },
    Provider {
        id: "opencode-go",
        label: "OpenCode GO",
        // The Go subscription is served from its own base, not the Zen pay-as-you-go one: pointing
        // it at Zen makes a Go key bill against Zen credits (or fail). Requests also need the
        // per-conversation session header, added in `authorize`.
        base_url: "https://opencode.ai/inference/go/openai/v1",
        vision: false,
    },
    Provider {
        id: "custom",
        label: "Custom (OpenAI-compatible)",
        base_url: "",
        vision: false,
    },
];

pub fn provider(id: &str) -> Option<&'static Provider> {
    PROVIDERS.iter().find(|p| p.id == id)
}

/// A saved connection: which provider, its base URL (editable for `custom` or when a gateway
/// moves) and the model the picker last chose. The API key is never in this file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Connection {
    pub id: String,
    pub provider: String,
    pub label: String,
    pub base_url: String,
    pub model: String,
}

/// One chat turn.
#[derive(Clone, Debug, PartialEq)]
pub enum Msg {
    System(String),
    User(String),
    Assistant(String),
}

impl Connection {
    /// Where the connections file lives: `<data dir>/<app id>/ai-connections.json`, or
    /// `ai-connections.json` in the test folder when [`store::TEST_DIR_VAR`] names one.
    pub fn store_path(app: &App) -> Option<PathBuf> {
        store::connections_path(store::test_dir().as_deref(), app.id)
    }

    /// Load every saved connection. A missing file is no connections, not an error; a broken
    /// one is an error, so a silent wipe can never pretend the setup is gone.
    pub fn load_all(app: &App) -> Result<Vec<Connection>, String> {
        let Some(path) = Self::store_path(app) else {
            return Ok(Vec::new());
        };
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let mut all: Vec<Connection> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
                for connection in &mut all {
                    normalize_connection(connection);
                }
                Ok(all)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(e.to_string()),
        }
    }

    /// Save every connection: write a sibling then rename over the real file.
    pub fn save_all(app: &App, all: &[Connection]) -> Result<(), String> {
        let Some(path) = Self::store_path(app) else {
            return Err("no data directory".into());
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(all).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
    }

    /// Where this connection's key lives: the OS keychain entry (the service name groups them
    /// under the app), or its line in the test folder's `keys.json` ([`store`]).
    fn vault(&self, app: &App) -> Result<store::Vault, String> {
        store::Vault::open(store::test_dir().as_deref(), app.id, &format!("ai-connection-{}", self.id))
    }

    /// Stores `key` in the OS keychain for this connection, bound to the origin of its current
    /// address (see [`destination`]): the key will only ever be sent to that scheme, host and port.
    ///
    /// A blank `key` (empty or only whitespace) writes nothing. The connections form never shows
    /// the saved key back, so saving the form again without retyping it hands over an empty field,
    /// and writing that would erase a working key. What happens instead depends on the connection
    /// saved under the same id in the connections file, which callers must call this **before**
    /// rewriting ([`Connection::save_all`]):
    ///
    /// - same provider and same base URL (compared after trimming spaces and a trailing `/`): the
    ///   stored key stays, still bound to the destination it was typed for;
    /// - another provider or another base URL, or no connection saved with this id: the stored key
    ///   is removed, so a key saved for one destination is never sent to another;
    /// - the connections file can't be read: nothing is removed and the error comes back.
    ///
    /// A key for an address that is not a plain `http://` or `https://` one is not saved.
    ///
    /// To remove the key outright, call [`Connection::clear_key`].
    pub fn set_key(&self, app: &App, key: &str) -> Result<(), String> {
        store_typed_key(
            self,
            key,
            || Self::load_all(app),
            |sealed| {
                self.vault(app)?.write(sealed)
            },
            || self.clear_key(app),
        )
    }

    /// The key to send to this connection's current address; empty when none is stored.
    ///
    /// A key saved for another origin is refused ([`KeyError::SavedForAnotherAddress`]), and so is
    /// a key saved before destinations were recorded unless the address is a built-in provider or
    /// this machine ([`KeyError::SavedBeforeDestinations`]); in that case the key is bound to the
    /// address here, once. See [`destination`].
    pub fn key(&self, app: &App) -> Result<String, KeyError> {
        let vault = self.vault(app).map_err(KeyError::Keychain)?;
        release_key(
            &self.effective_base(),
            &self.provider,
            || vault.read(),
            |sealed| vault.write(sealed),
        )
    }

    /// The key a "fetch models" request from the connections form carries, for this connection as
    /// the form has it now (a draft, not saved yet). Nothing is written to or removed from the
    /// keychain: the form's Cancel must leave the saved key exactly as it was.
    ///
    /// - a key typed in the form: that key, for this request only;
    /// - a blank field: the saved key under this connection's id, if it may go to the draft's
    ///   address (the same rule as [`Connection::key`], without binding an old key); otherwise no
    ///   key at all (a key saved for another address or another provider stays where it is).
    ///
    /// A keychain that can't be read, or an entry in an unknown format, is an error.
    pub fn key_for_models(&self, app: &App, typed: &str) -> Result<String, KeyError> {
        if !typed.trim().is_empty() {
            return Ok(typed.to_owned());
        }
        let vault = self.vault(app).map_err(KeyError::Keychain)?;
        saved_key_for_models(&self.effective_base(), &self.provider, || vault.read())
    }

    /// The key as stored, without checking where it may go; empty when none is stored, an error
    /// when the keychain can't be read or the entry is in an unknown format.
    ///
    /// Only for the migrations that copy a key from an app's old keychain service into the current
    /// one ([`Connection::import_key`]) and for [`Connection::has_key`]: a key read here must never
    /// be sent. Requests go through [`Connection::key`].
    #[doc(hidden)]
    pub fn stored_key(&self, app: &App) -> Result<String, String> {
        self.vault(app)?.read().and_then(|raw| stored_text(&raw))
    }

    /// Stores a key that the user did not type for this connection now (a key copied from the
    /// keychain service of the app's old name), without a destination: [`Connection::key`] then
    /// releases it only under the rule for keys saved before destinations were recorded, so a
    /// connections file edited by hand never decides where an imported key goes. A blank key
    /// writes nothing.
    pub fn import_key(&self, app: &App, key: &str) -> Result<(), String> {
        match import_text(key) {
            Some(key) => self.vault(app)?.write(key),
            None => Ok(()),
        }
    }

    /// Whether a key is stored for this connection, wherever it may go.
    pub fn has_key(&self, app: &App) -> bool {
        self.stored_key(app).map(|k| !k.is_empty()).unwrap_or(false)
    }

    pub fn clear_key(&self, app: &App) -> Result<(), String> {
        self.vault(app)?.delete()
    }

    fn effective_base(&self) -> String {
        let base = self.base_url.trim().trim_end_matches('/').to_owned();
        if base.is_empty() {
            provider(&self.provider)
                .map(|p| p.base_url.trim_end_matches('/').to_owned())
                .unwrap_or_default()
        } else {
            base
        }
    }
}

/// What a blank key does to the key already stored for a connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlankKey {
    /// The stored key belongs to this same destination: it stays.
    Keep,
    /// The stored key (if any) was saved for another destination, or for nothing on record: it goes.
    Clear,
}

/// Whether a blank key keeps the stored one: only when `new` goes to the same provider and the
/// same base URL as the connection `saved` under its id.
fn blank_key_action(saved: Option<&Connection>, new: &Connection) -> BlankKey {
    match saved {
        Some(saved)
            if saved.provider.trim() == new.provider.trim()
                && saved.effective_base() == new.effective_base() =>
        {
            BlankKey::Keep
        }
        _ => BlankKey::Clear,
    }
}

/// What [`Connection::set_key`] does with the key the user typed for `new`, with the connections
/// file and the keychain behind closures (so the rule can be tested without touching either).
/// `write` receives the keychain text: the key sealed with the origin of `new`'s address.
fn store_typed_key(
    new: &Connection,
    key: &str,
    load_saved: impl FnOnce() -> Result<Vec<Connection>, String>,
    write: impl FnOnce(&str) -> Result<(), String>,
    clear: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    if !key.trim().is_empty() {
        let base = new.effective_base();
        let Some(origin) = destination::origin(&base) else {
            return Err(format!("the key wasn't saved: \"{base}\" isn't an http:// or https:// address"));
        };
        return write(&destination::seal(&origin, key)?);
    }
    let all = load_saved()?;
    match blank_key_action(all.iter().find(|saved| saved.id == new.id), new) {
        BlankKey::Keep => Ok(()),
        BlankKey::Clear => clear(),
    }
}

/// The key inside the keychain text `raw`, wherever it may go ([`Connection::stored_key`]).
fn stored_text(raw: &str) -> Result<String, String> {
    Stored::open(raw).map(|stored| stored.key().to_owned()).map_err(|e| e.to_string())
}

/// The keychain text [`Connection::import_key`] writes for `key`: the key alone, with no
/// destination; nothing for a blank key.
fn import_text(key: &str) -> Option<&str> {
    (!key.trim().is_empty()).then_some(key)
}

/// What [`Connection::key`] hands out for a connection at `address`, with the keychain behind
/// closures (so the rule can be tested without touching it): the stored key if it may go there,
/// binding an old unbound key first when the address vouches for it.
fn release_key(
    address: &str,
    provider: &str,
    read: impl FnOnce() -> Result<String, String>,
    write: impl FnOnce(&str) -> Result<(), String>,
) -> Result<String, KeyError> {
    let raw = read().map_err(KeyError::Keychain)?;
    match destination::release(&raw, address, provider)? {
        Release::Send(key) => Ok(key),
        Release::Bind { key, sealed } => {
            write(&sealed).map_err(KeyError::Keychain)?;
            Ok(key)
        }
    }
}

/// The saved key a models request for a draft at `address` may carry ([`Connection::key_for_models`]),
/// with the keychain read behind a closure. There is no way to write here: an old key the address
/// vouches for is used without being bound, and a key for another address is simply not used.
fn saved_key_for_models(address: &str, provider: &str, read: impl FnOnce() -> Result<String, String>) -> Result<String, KeyError> {
    match release_key(address, provider, read, |_| Ok(())) {
        Ok(key) => Ok(key),
        Err(KeyError::SavedForAnotherAddress { .. } | KeyError::SavedBeforeDestinations { .. }) => Ok(String::new()),
        Err(error) => Err(error),
    }
}

/// A result arriving on a background thread. The UI polls `poll` every frame.
pub struct Job<T: Send + 'static> {
    rx: std::sync::mpsc::Receiver<Result<T, String>>,
}

impl<T: Send + 'static> Job<T> {
    pub fn spawn(run: impl FnOnce() -> Result<T, String> + Send + 'static) -> Job<T> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(run());
        });
        Job { rx }
    }

    pub fn poll(&self) -> Option<Result<T, String>> {
        self.rx.try_recv().ok()
    }
}

/// One `Authorization: Bearer` header when a key is set; OpenRouter also takes a title, which
/// keeps its dashboard readable.
fn authorize(app: &App, conn: &Connection, key: &str) -> Vec<(String, String)> {
    let mut headers = Vec::new();
    if !key.is_empty() {
        headers.push(("Authorization".to_owned(), format!("Bearer {key}")));
    }
    if conn.provider == "openrouter" {
        headers.push(("HTTP-Referer".to_owned(), app.url.to_owned()));
        headers.push(("X-Title".to_owned(), app.id.to_owned()));
    }
    if conn.provider == "opencode-go" {
        // The Go gateway routes by a session id; a missing/invalid one turns the request into a
        // pay-as-you-go Models request. The validated recipe (the user's working extension and the
        // opencode harnesses) is a fresh UUID per request: `crypto.randomUUID()`.
        headers.push(("x-opencode-session".to_owned(), uuid_v4()));
        headers.push(("x-opencode-client".to_owned(), app.id.to_owned()));
        headers.push(("User-Agent".to_owned(), format!("{}/1.0", app.id)));
    }
    headers
}

/// A UUID v4-shaped id (8-4-4-4-12 hex, version 4, variant 10xx). The Go gateway only needs a unique
/// session id per request; this is the shape `crypto.randomUUID()` produces, without a `uuid` crate.
fn uuid_v4() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_nanos()).unwrap_or(0);
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
    let bits = nanos ^ ((counter as u128) << 64) ^ 0x9E37_79B9_7F4A_7C15_1234_5678_9ABC_DEF0;
    let mut bytes = bits.to_be_bytes();
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

/// Fix the base URL of a connection saved before a preset moved. The `opencode-go` preset pointed at
/// the Zen (`/zen/v1`) base in earlier versions; a connection created then keeps billing the Zen
/// pay-as-you-go account even though the Go plan is paid. A saved base equal to the *other* preset's
/// default is the stale copy, so it is replaced by the provider's own base. A hand-edited base that
/// is neither default is left alone.
fn normalize_connection(conn: &mut Connection) {
    let Some(own) = provider(&conn.provider) else { return };
    let base = conn.base_url.trim().trim_end_matches('/');
    if own.base_url.is_empty() || base.is_empty() || base == own.base_url.trim_end_matches('/') {
        return;
    }
    let stale = PROVIDERS
        .iter()
        .any(|other| other.id != own.id && !other.base_url.is_empty() && other.base_url.trim_end_matches('/') == base);
    if stale {
        conn.base_url = own.base_url.to_owned();
    }
}

/// The `/models` URL and its headers for the OpenAI-compatible providers.
fn models_url(
    app: &App,
    conn: &Connection,
    key: &str,
) -> Result<(String, Vec<(String, String)>), String> {
    let base = conn.effective_base();
    if base.is_empty() {
        return Err("the connection has no base URL".into());
    }
    Ok((format!("{base}/models"), authorize(app, conn, key)))
}

/// Gemini's OpenAI-compatible base (`…/v1beta/openai`) has **no** `/models` list: that route is 404
/// (verified against the live service). The native list lives one level up (`…/v1beta/models`),
/// authenticates with `x-goog-api-key`, and answers `{ "models": [{ "name": "models/…" }] }`.
fn gemini_models_base(conn: &Connection) -> String {
    let base = conn.effective_base();
    base.strip_suffix("/openai").map(str::to_owned).unwrap_or(base)
}

/// The ids from Gemini's native model list, keeping only the chat models (`generateContent`) and
/// dropping the `models/` prefix the OpenAI-compatible chat endpoint does not expect.
fn parse_gemini_models(body: &str) -> Result<Vec<String>, String> {
    let value: serde_json::Value = serde_json::from_str(body).map_err(|e| e.to_string())?;
    let models = value.get("models").and_then(|m| m.as_array()).ok_or("the answer has no models")?;
    let mut out: Vec<String> = models
        .iter()
        .filter(|model| {
            model
                .get("supportedGenerationMethods")
                .and_then(|methods| methods.as_array())
                .is_none_or(|methods| methods.iter().any(|method| method.as_str() == Some("generateContent")))
        })
        .filter_map(|model| model.get("name").and_then(|name| name.as_str()).map(|name| name.strip_prefix("models/").unwrap_or(name).to_owned()))
        .collect();
    out.sort();
    Ok(out)
}

/// The provider's model list, sorted for the picker.
pub fn list_models(app: &App, conn: &Connection) -> Result<Vec<String>, String> {
    let key = conn.key(app)?;
    list_models_with_key(app, conn, &key)
}

/// [`list_models`] with the key handed over by the caller (the keychain is skipped), so the transport
/// can be exercised end to end in tests.
pub fn list_models_with_key(app: &App, conn: &Connection, key: &str) -> Result<Vec<String>, String> {
    // Gemini's OpenAI-compatible route has no model list; use its native one.
    if conn.provider == "gemini" {
        let base = gemini_models_base(conn);
        if base.is_empty() {
            return Err("the connection has no base URL".into());
        }
        let url = format!("{base}/models");
        guard_key(&url, key)?;
        let mut response = agent().get(&url).header("x-goog-api-key", key).call().map_err(|e| format!("{e}"))?;
        let status = response.status();
        let body = response.body_mut().read_to_string().map_err(|e| e.to_string())?;
        if !status.is_success() {
            return Err(provider_error(status, &body));
        }
        return parse_gemini_models(&body);
    }
    let (url, headers) = models_url(app, conn, key)?;
    guard_key(&url, key)?;
    let mut req = agent().get(&url);
    for (k, v) in headers {
        req = req.header(&k, &v);
    }
    let mut response = req.call().map_err(|e| format!("{e}"))?;
    let status = response.status();
    let body = response.body_mut().read_to_string().map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(provider_error(status, &body));
    }
    let value: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let mut out: Vec<String> = value
        .get("data")
        .and_then(|d| d.as_array())
        .map(|a| a.iter().filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(str::to_owned)).collect())
        .unwrap_or_default();
    out.sort();
    Ok(out)
}

/// A chat request: the whole conversation, the document context already folded into the turns by
/// the caller.
pub fn chat(app: &App, conn: &Connection, history: &[Msg]) -> Result<String, String> {
    let base = conn.effective_base();
    if base.is_empty() {
        return Err("the connection has no base URL".into());
    }
    if conn.model.is_empty() {
        return Err("no model chosen".into());
    }
    let key = conn.key(app)?;
    let messages: Vec<serde_json::Value> = history
        .iter()
        .map(|m| match m {
            Msg::System(t) => serde_json::json!({ "role": "system", "content": t }),
            Msg::User(t) => serde_json::json!({ "role": "user", "content": t }),
            Msg::Assistant(t) => serde_json::json!({ "role": "assistant", "content": t }),
        })
        .collect();
    let body = serde_json::json!({ "model": conn.model, "messages": messages }).to_string();
    guard_key(&base, &key)?;
    let mut builder = agent().post(&format!("{base}/chat/completions")).header("Content-Type", "application/json");
    for (k, v) in authorize(app, conn, &key) {
        builder = builder.header(&k, &v);
    }
    let mut response = builder.send(body.as_bytes()).map_err(|e| e.to_string())?;
    let status = response.status();
    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(provider_error(status, &text));
    }
    parse_chat(&text)
}

/// A vision request: one picture plus the instruction, as a one-turn conversation.
pub fn vision(
    app: &App,
    conn: &Connection,
    instruction: &str,
    png: &[u8],
) -> Result<String, String> {
    let base = conn.effective_base();
    if base.is_empty() {
        return Err("the connection has no base URL".into());
    }
    if conn.model.is_empty() {
        return Err("no model chosen".into());
    }
    let key = conn.key(app)?;
    let data = format!("data:image/png;base64,{}", base64(png));
    let body = serde_json::json!({
        "model": conn.model,
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": instruction },
            { "type": "image_url", "image_url": { "url": data } },
        ]}]
    })
    .to_string();
    guard_key(&base, &key)?;
    let mut builder = agent().post(&format!("{base}/chat/completions")).header("Content-Type", "application/json");
    for (k, v) in authorize(app, conn, &key) {
        builder = builder.header(&k, &v);
    }
    let mut response = builder.send(body.as_bytes()).map_err(|e| e.to_string())?;
    let status = response.status();
    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(provider_error(status, &text));
    }
    parse_chat(&text)
}

/// A streaming chat: `on_delta` receives each piece of the answer as it arrives, and the whole text
/// comes back at the end.
///
/// The wire format is the OpenAI `stream: true` one (SSE): the provider sends `data:` lines, one
/// JSON object per event carrying `choices[0].delta.content`, and `data: [DONE]` closes it. Ollama,
/// llama-server and every OpenAI-compatible gateway speak it; a provider that ignores `stream`
/// answers with a plain body, which [`read_stream`] still reads (one event, whole text).
pub fn chat_stream(
    app: &App,
    conn: &Connection,
    history: &[Msg],
    on_delta: impl FnMut(&str),
) -> Result<String, String> {
    let key = conn.key(app)?;
    chat_stream_with_key(app, conn, &key, history, on_delta)
}

/// [`chat_stream`], with the key handed over by the caller instead of read from the OS keychain.
/// The suite keeps its key there; a test (or a caller that stores the secret elsewhere) supplies it
/// directly, so the transport can be exercised end to end without touching the keychain. The key is
/// never written anywhere by this crate.
pub fn chat_stream_with_key(
    app: &App,
    conn: &Connection,
    key: &str,
    history: &[Msg],
    mut on_delta: impl FnMut(&str),
) -> Result<String, String> {
    let base = conn.effective_base();
    if base.is_empty() {
        return Err("the connection has no base URL".into());
    }
    if conn.model.is_empty() {
        return Err("no model chosen".into());
    }
    let messages: Vec<serde_json::Value> = history
        .iter()
        .map(|m| match m {
            Msg::System(t) => serde_json::json!({ "role": "system", "content": t }),
            Msg::User(t) => serde_json::json!({ "role": "user", "content": t }),
            Msg::Assistant(t) => serde_json::json!({ "role": "assistant", "content": t }),
        })
        .collect();
    let body = serde_json::json!({ "model": conn.model, "messages": messages, "stream": true })
        .to_string();
    guard_key(&base, key)?;
    let mut builder = agent().post(&format!("{base}/chat/completions")).header("Content-Type", "application/json");
    for (k, v) in authorize(app, conn, key) {
        builder = builder.header(&k, &v);
    }
    let mut response = builder.send(body.as_bytes()).map_err(|e| e.to_string())?;
    let status = response.status();
    if !status.is_success() {
        // The provider's own message is the only useful thing here (a bad key, a moved model).
        let text = response.body_mut().read_to_string().unwrap_or_default();
        return Err(provider_error(status, &text));
    }
    read_stream(
        std::io::BufReader::new(response.body_mut().as_reader()),
        &mut on_delta,
    )
}

/// Reads an OpenAI-style SSE body. Split from the request so the contract is testable without a
/// network: the deltas in order, the joined answer, the provider's error, and a plain body.
fn read_stream(
    reader: impl std::io::BufRead,
    on_delta: &mut impl FnMut(&str),
) -> Result<String, String> {
    let mut answer = String::new();
    for line in reader.lines() {
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                // A provider that never sends `[DONE]` and never closes the stream (keep-alive)
                // hits the body deadline. If the text already arrived, keep it; if nothing came,
                // the timeout is the error the user has to see.
                if answer.is_empty() {
                    return Err(format!("reading the answer failed: {error}"));
                }
                break;
            }
        };
        // SSE comments (`:`), the blank line between events, and `event:`/`id:` fields carry nothing
        // this client shows.
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            break;
        }
        let value: serde_json::Value = match serde_json::from_str(data) {
            Ok(value) => value,
            // A provider that ignored `stream` sends the plain chat JSON: read it whole.
            Err(_) => return parse_chat(data),
        };
        if let Some(error) = body_error(&value) {
            return Err(error);
        }
        // A non-streaming answer inside a `data:` line: the whole chat JSON, done.
        if value.pointer("/choices/0/message/content").is_some() {
            return parse_chat(data);
        }
        if let Some(delta) = value
            .pointer("/choices/0/delta/content")
            .and_then(|c| c.as_str())
        {
            answer.push_str(delta);
            on_delta(delta);
        }
    }
    if answer.is_empty() {
        Err("the stream ended without text".into())
    } else {
        Ok(answer)
    }
}

/// The provider's reason for a non-2xx answer, always after `HTTP {status}` (the apps' error panel
/// reads the status from there): the message the JSON body carries (see [`error_reason`]), else
/// the raw body, else nothing. Never empty, so the caller always has something to show the user.
fn provider_error(status: impl std::fmt::Display, body: &str) -> String {
    let reason = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|value| error_reason(&value));
    if let Some(reason) = reason {
        return format!("HTTP {status}: {reason}");
    }
    let text = body.trim();
    if text.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {text}")
    }
}

/// The reason an error JSON gives, most useful first: OpenRouter puts the upstream provider's own
/// message in `error.metadata.raw` (the plain `error.message` there is only "Provider returned
/// error"), then the usual `error.message`, then a top-level `message`. The provider name, when
/// there is one, goes in front: it turns "rate-limited" into something actionable.
fn error_reason(value: &serde_json::Value) -> Option<String> {
    let error = value.get("error");
    let metadata = error.and_then(|e| e.get("metadata"));
    let message = metadata
        .and_then(|m| m.get("raw"))
        .and_then(|r| r.as_str())
        .or_else(|| error.and_then(|e| e.get("message")).and_then(|m| m.as_str()))
        .or_else(|| value.get("message").and_then(|m| m.as_str()))?;
    let provider = metadata
        .and_then(|m| m.get("provider_name"))
        .and_then(|p| p.as_str());
    Some(match provider {
        Some(provider) => format!("{provider}: {message}"),
        None => message.to_owned(),
    })
}

/// The error a 200 body carries (an SSE `data: {"error": ...}` event, or a plain chat answer that
/// is an error), `None` when it carries none. Such an error has no HTTP status of its own: a
/// numeric `error.code` (or `error.status`) that is an HTTP status stands in for it, written the
/// way [`provider_error`] writes a real one; a string code (`"invalid_api_key"`) leaves the message
/// as it is.
fn body_error(value: &serde_json::Value) -> Option<String> {
    let error = value.get("error")?;
    let reason = error_reason(value).unwrap_or_else(|| "unknown provider error".to_owned());
    let status = ["code", "status"]
        .iter()
        .filter_map(|key| error.get(*key).and_then(serde_json::Value::as_u64))
        .filter_map(|code| u16::try_from(code).ok())
        .filter(|code| (100..=599).contains(code))
        .find_map(|code| ureq::http::StatusCode::from_u16(code).ok());
    Some(match status {
        Some(status) => format!("HTTP {status}: {reason}"),
        None => reason,
    })
}

/// The one shape every OpenAI-compatible chat answer takes. A provider error body has no
/// choices: surface its text so the panel can show why.
fn parse_chat(body: &str) -> Result<String, String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("unreadable answer: {e}"))?;
    if let Some(error) = body_error(&value) {
        return Err(error);
    }
    value
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .map(str::to_owned)
        .ok_or_else(|| format!("the answer has no text: {body}"))
}

/// Standard base64 (RFC 4648), padding included: data URIs want it.
fn base64(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conn(provider: &str, base_url: &str) -> Connection {
        Connection {
            id: "localtest".into(),
            provider: provider.into(),
            label: String::new(),
            base_url: base_url.into(),
            model: "m".into(),
        }
    }

    /// What [`store_typed_key`] did: the key written, and whether the stored one was cleared.
    #[derive(Debug, Default, PartialEq)]
    struct Effect {
        written: Option<String>,
        cleared: bool,
    }

    /// Runs [`store_typed_key`] against `saved` (the connections file) with recording closures.
    fn store(
        new: &Connection,
        key: &str,
        saved: Result<Vec<Connection>, String>,
    ) -> (Result<(), String>, Effect) {
        let mut effect = Effect::default();
        let written = &mut effect.written;
        let cleared = &mut effect.cleared;
        let result = store_typed_key(
            new,
            key,
            || saved,
            |key| {
                *written = Some(key.to_owned());
                Ok(())
            },
            || {
                *cleared = true;
                Ok(())
            },
        );
        (result, effect)
    }

    /// The connections form never shows the saved key back, so saving it again without retyping
    /// hands over an empty field: that must keep the stored key, not overwrite it with nothing.
    #[test]
    fn a_blank_key_keeps_the_stored_one() {
        let openai = conn("openai", "https://api.openai.com/v1");
        for blank in ["", "   ", "\t\n"] {
            let (result, effect) = store(&openai, blank, Ok(vec![openai.clone()]));
            assert_eq!(result, Ok(()));
            assert_eq!(effect, Effect::default(), "blank key {blank:?}");
        }
    }

    /// A blank key for another destination removes the stored key: it was saved for the old one.
    #[test]
    fn a_blank_key_for_another_destination_clears_the_stored_one() {
        let saved = conn("openai", "https://api.openai.com/v1");
        let ollama = conn("custom", "http://localhost:11434/v1");
        let (result, effect) = store(&ollama, "", Ok(vec![saved]));
        assert_eq!(result, Ok(()));
        let cleared = Effect {
            written: None,
            cleared: true,
        };
        assert_eq!(effect, cleared);
    }

    /// A broken connections file can't tell which destination the key was for: nothing is removed.
    #[test]
    fn a_blank_key_with_an_unreadable_file_removes_nothing() {
        let openai = conn("openai", "https://api.openai.com/v1");
        let (result, effect) = store(&openai, "", Err("broken".into()));
        assert_eq!(result, Err("broken".to_owned()));
        assert_eq!(effect, Effect::default());
    }

    #[test]
    fn a_typed_key_is_stored_with_its_destination() {
        let openai = conn("openai", "https://api.openai.com/v1");
        let (result, effect) = store(&openai, "sk-new", Err("not read".into()));
        assert_eq!(result, Ok(()));
        let written = Effect {
            written: Some(destination::seal("https://api.openai.com", "sk-new").expect("sealed")),
            cleared: false,
        };
        assert_eq!(effect, written);
    }

    /// A key is only stored for an address it can be bound to.
    #[test]
    fn a_typed_key_for_no_address_is_not_stored() {
        for base in ["https://api.openai.com@evil.example/v1", "ftp://example.com"] {
            let (result, effect) = store(&conn("custom", base), "sk-new", Ok(Vec::new()));
            assert!(result.is_err_and(|e| e.contains("isn't an http:// or https:// address")), "{base}");
            assert_eq!(effect, Effect::default());
        }
        // a custom connection with no base has no preset to fall back on
        let (result, _) = store(&conn("custom", ""), "sk-new", Ok(Vec::new()));
        assert!(result.is_err());
    }

    /// Saves `key` for `saved` through the form path, then reads it for a request to `address`.
    fn saved_then_sent(saved: &Connection, key: &str, address: &str) -> Result<String, KeyError> {
        let (result, effect) = store(saved, key, Ok(Vec::new()));
        assert_eq!(result, Ok(()));
        let raw = effect.written.expect("the key was written");
        release_key(address, &saved.provider, || Ok(raw), |_| panic!("a bound key is never rewritten"))
    }

    /// The connections file holds no secret and can be edited by hand: a key typed for one host
    /// never goes to the host the file was changed to.
    #[test]
    fn an_address_changed_by_hand_gets_no_key() {
        let openai = conn("openai", "https://api.openai.com/v1");
        let error = saved_then_sent(&openai, "sk-1", "https://evil.example/v1").expect_err("refused");
        assert_eq!(
            error,
            KeyError::SavedForAnotherAddress { saved: "https://api.openai.com".into(), current: "https://evil.example".into() }
        );
        // what reaches the caller of `chat` is the message that says what to do
        let message: String = error.into();
        assert!(message.contains("Type the key again"), "{message}");
    }

    #[test]
    fn the_same_origin_with_another_path_gets_the_key() {
        let openai = conn("openai", "https://api.openai.com/v1");
        assert_eq!(saved_then_sent(&openai, "sk-1", "https://api.openai.com/v2/"), Ok("sk-1".into()));
        assert_eq!(saved_then_sent(&openai, "sk-1", "https://API.openai.com:443/v1"), Ok("sk-1".into()));
    }

    /// A key saved before destinations were recorded is bound, once, to a preset or local address.
    #[test]
    fn an_old_key_is_bound_to_a_preset_address_on_first_use() {
        let mut written = None;
        let key = release_key("https://openrouter.ai/api/v1", "openrouter", || Ok("sk-old".into()), |sealed| {
            written = Some(sealed.to_owned());
            Ok(())
        });
        assert_eq!(key, Ok("sk-old".into()));
        assert_eq!(written, Some(destination::seal("https://openrouter.ai", "sk-old").expect("sealed")));
        // and from then on it is an ordinary bound key
        let raw = written.unwrap_or_default();
        let moved = release_key("https://evil.example/v1", "openrouter", || Ok(raw), |_| panic!("not rewritten"));
        assert!(matches!(moved, Err(KeyError::SavedForAnotherAddress { .. })));
    }

    /// An old key and an address nothing vouches for (the file may have been edited before the
    /// rule existed): the key stays where it is, unbound, and must be typed again.
    #[test]
    fn an_old_key_on_an_unknown_address_is_refused_and_left_unbound() {
        let key = release_key("https://evil.example/v1", "openai", || Ok("sk-old".into()), |_| panic!("not bound"));
        assert_eq!(key, Err(KeyError::SavedBeforeDestinations { current: "https://evil.example".into() }));
    }

    #[test]
    fn a_keychain_that_cannot_bind_an_old_key_is_an_error() {
        let key = release_key("https://api.openai.com/v1", "openai", || Ok("sk-old".into()), |_| Err("locked".into()));
        assert_eq!(key, Err(KeyError::Keychain("locked".into())));
        let unreadable = release_key("https://api.openai.com/v1", "openai", || Err("no keychain".into()), |_| Ok(()));
        assert_eq!(unreadable, Err(KeyError::Keychain("no keychain".into())));
    }

    /// What `import_key` writes is read back by `stored_key` and `has_key` as the key, and by
    /// `key` under the rule for keys with no destination.
    #[test]
    fn an_imported_key_has_no_destination() {
        let raw = import_text("sk-old").expect("written").to_owned();
        assert_eq!(stored_text(&raw), Ok("sk-old".into()));
        assert!(stored_text(&raw).is_ok_and(|key| !key.is_empty()), "has_key");
        let mut bound = None;
        let sent = release_key("https://api.openai.com/v1", "openai", || Ok(raw.clone()), |sealed| {
            bound = Some(sealed.to_owned());
            Ok(())
        });
        assert_eq!(sent, Ok("sk-old".into()));
        assert_eq!(bound, Some(destination::seal("https://api.openai.com", "sk-old").expect("sealed")));
        // the address was edited to another provider's preset: the imported key stays home
        let moved = release_key("https://api.groq.com/openai/v1", "openai", || Ok(raw), |_| panic!("not bound"));
        assert!(matches!(moved, Err(KeyError::SavedBeforeDestinations { .. })));
    }

    #[test]
    fn a_blank_key_is_not_imported() {
        for blank in ["", "  ", "\n"] {
            assert_eq!(import_text(blank), None, "{blank:?}");
        }
    }

    /// `stored_key` (and `has_key`) see the key through the sealed format, and report a format they
    /// don't know instead of handing the entry out as a key.
    #[test]
    fn the_stored_key_is_the_key_inside_the_entry() {
        assert_eq!(stored_text(""), Ok(String::new()));
        assert_eq!(stored_text("sk-plain"), Ok("sk-plain".into()));
        let sealed = destination::seal("https://api.openai.com", "sk-1").expect("sealed");
        assert_eq!(stored_text(&sealed), Ok("sk-1".into()));
        assert!(stored_text(r#"{"local_ai_key":2,"destination":"x","key":"sk-1"}"#).is_err());
    }

    /// "Fetch models" with a draft for another provider and a blank key field: the saved key is
    /// neither sent there nor touched (the form may still be cancelled).
    #[test]
    fn fetching_models_for_another_destination_sends_no_key_and_keeps_the_saved_one() {
        let saved = destination::seal("https://generativelanguage.googleapis.com", "gemini-key").expect("sealed");
        let groq = conn("groq", "https://api.groq.com/openai/v1");
        let key = saved_key_for_models(&groq.effective_base(), &groq.provider, || Ok(saved.clone()));
        assert_eq!(key, Ok(String::new()));
        // what the old form did, `set_key` with the blank field, removes the saved key
        let (_, effect) = store(&groq, "", Ok(vec![conn("gemini", "")]));
        assert!(effect.cleared, "the bug this replaces");
    }

    #[test]
    fn fetching_models_for_the_same_destination_uses_the_saved_key() {
        let saved = destination::seal("https://generativelanguage.googleapis.com", "gemini-key").expect("sealed");
        let gemini = conn("gemini", "https://generativelanguage.googleapis.com/v1beta/openai");
        assert_eq!(saved_key_for_models(&gemini.effective_base(), &gemini.provider, || Ok(saved)), Ok("gemini-key".into()));
        // an old key its own preset vouches for is used, not bound
        assert_eq!(saved_key_for_models(&gemini.effective_base(), &gemini.provider, || Ok("old".into())), Ok("old".into()));
    }

    #[test]
    fn fetching_models_reports_a_keychain_it_cannot_read() {
        let key = saved_key_for_models("https://api.openai.com/v1", "openai", || Err("locked".into()));
        assert_eq!(key, Err(KeyError::Keychain("locked".into())));
    }

    const STORE_TEST_APP: App = App { id: "LocalAiStoreTest", url: "https://example.invalid" };
    const STORE_TEST_OLD_APP: App = App { id: "LocalAiStoreTestOld", url: "https://example.invalid" };

    /// The whole public path (save, set_key, key, key_for_models, import_key, clear_key) with
    /// [`store::TEST_DIR_VAR`] set. Only the next test runs it, in a child process with the variable
    /// set to a temporary folder: a plain test run returns at once, so it never touches the user's
    /// setup.
    #[test]
    fn child_process_with_a_test_folder() {
        let Some(dir) = store::test_dir() else { return };
        assert!(dir.starts_with(std::env::temp_dir()), "only ever a temporary folder: {}", dir.display());
        let openai = conn("openai", "https://api.openai.com/v1");
        Connection::save_all(&STORE_TEST_APP, std::slice::from_ref(&openai)).expect("saved");
        assert_eq!(Connection::load_all(&STORE_TEST_APP), Ok(vec![openai.clone()]));
        openai.set_key(&STORE_TEST_APP, "sk-test").expect("key saved");
        assert!(openai.has_key(&STORE_TEST_APP));
        assert_eq!(openai.key(&STORE_TEST_APP), Ok("sk-test".into()));
        assert_eq!(openai.key_for_models(&STORE_TEST_APP, ""), Ok("sk-test".into()));
        let moved = conn("openai", "https://evil.example/v1");
        assert!(matches!(moved.key(&STORE_TEST_APP), Err(KeyError::SavedForAnotherAddress { .. })));
        // The incident: "Fetch models" with a draft for another provider and a blank key field
        // must leave the saved key exactly as it was (byte for byte), not remove it.
        let keys = dir.join("keys.json");
        let before = std::fs::read(&keys).expect("keys.json");
        let groq_draft = conn("groq", "https://api.groq.com/openai/v1");
        assert_eq!(groq_draft.key_for_models(&STORE_TEST_APP, ""), Ok(String::new()), "no key for another destination");
        assert_eq!(groq_draft.key_for_models(&STORE_TEST_APP, "  "), Ok(String::new()));
        assert_eq!(std::fs::read(&keys).expect("keys.json"), before, "the saved key is untouched");
        assert_eq!(openai.key(&STORE_TEST_APP), Ok("sk-test".into()));
        openai.import_key(&STORE_TEST_OLD_APP, "sk-old").expect("imported");
        assert_eq!(openai.stored_key(&STORE_TEST_OLD_APP), Ok("sk-old".into()));
        openai.clear_key(&STORE_TEST_APP).expect("cleared");
        assert!(!openai.has_key(&STORE_TEST_APP));
        assert_eq!(openai.key(&STORE_TEST_APP), Ok(String::new()));
    }

    /// With the test folder variable set, the connections file and the keys stay in that folder:
    /// nothing under the user's data dir, and no keychain (the keys are in its `keys.json`).
    #[test]
    fn a_test_folder_keeps_connections_and_keys_out_of_the_users_setup() {
        if store::test_dir().is_some() {
            return; // this is the child itself
        }
        let dir = std::env::temp_dir().join(format!("local-ai-test-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let output = std::process::Command::new(std::env::current_exe().expect("the test binary"))
            .args(["--exact", "tests::child_process_with_a_test_folder", "--test-threads=1"])
            .env(store::TEST_DIR_VAR, &dir)
            .output()
            .expect("the child ran");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&output.stderr));
        let mut files: Vec<String> =
            std::fs::read_dir(&dir).expect("dir").filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        files.sort();
        assert_eq!(files, ["ai-connections.json", "keys.json"]);
        let keys = std::fs::read_to_string(dir.join("keys.json")).expect("keys");
        assert!(keys.contains("LocalAiStoreTestOld/ai-connection-localtest") && !keys.contains("sk-test"), "{keys}");
        let real = store::connections_path(None, STORE_TEST_APP.id).and_then(|path| path.parent().map(std::path::Path::to_path_buf));
        assert!(real.is_none_or(|real| !real.exists()), "nothing under the user's data dir");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn no_stored_key_releases_an_empty_one_anywhere() {
        assert_eq!(release_key("https://evil.example", "openai", || Ok(String::new()), |_| panic!("nothing to bind")), Ok(String::new()));
    }

    #[test]
    fn a_keychain_failure_is_reported() {
        let openai = conn("openai", "https://api.openai.com/v1");
        let result = store_typed_key(
            &openai,
            "sk-new",
            || Ok(Vec::new()),
            |_| Err("locked".to_owned()),
            || Ok(()),
        );
        assert_eq!(result, Err("locked".to_owned()));
    }

    #[test]
    fn the_same_destination_keeps_the_key() {
        let saved = conn("openai", "https://api.openai.com/v1");
        assert_eq!(blank_key_action(Some(&saved), &saved), BlankKey::Keep);
    }

    #[test]
    fn another_base_clears_the_key() {
        let saved = conn("custom", "https://gateway.example/v1");
        let new = conn("custom", "https://other.example/v1");
        assert_eq!(blank_key_action(Some(&saved), &new), BlankKey::Clear);
    }

    #[test]
    fn another_provider_with_the_same_base_clears_the_key() {
        let saved = conn("openai", "https://api.openai.com/v1");
        let new = conn("custom", "https://api.openai.com/v1");
        assert_eq!(blank_key_action(Some(&saved), &new), BlankKey::Clear);
    }

    /// The comparison is on the effective base: spaces, a trailing `/` and an empty base that
    /// stands for the provider's own default are the same destination.
    #[test]
    fn spacing_and_a_trailing_slash_are_the_same_base() {
        let saved = conn("openai", "https://api.openai.com/v1");
        let same = [
            " https://api.openai.com/v1/ ",
            "https://api.openai.com/v1/",
            "",
        ];
        for base in same {
            let action = blank_key_action(Some(&saved), &conn("openai", base));
            assert_eq!(action, BlankKey::Keep, "{base:?}");
        }
    }

    #[test]
    fn no_saved_connection_clears_the_key() {
        let new = conn("openai", "https://api.openai.com/v1");
        assert_eq!(blank_key_action(None, &new), BlankKey::Clear);
    }

    #[test]
    fn remote_to_localhost_clears_the_key() {
        let saved = conn("custom", "https://gateway.example/v1");
        let new = conn("custom", "http://localhost:11434/v1");
        assert_eq!(blank_key_action(Some(&saved), &new), BlankKey::Clear);
    }

    #[test]
    fn parses_a_chat_answer() {
        let body = serde_json::json!({ "choices": [{ "message": { "role": "assistant", "content": "olá" } }] }).to_string();
        assert_eq!(parse_chat(&body).unwrap(), "olá");
    }

    #[test]
    fn surfaces_a_provider_error() {
        let body = serde_json::json!({ "error": { "message": "bad key" } }).to_string();
        assert_eq!(parse_chat(&body).unwrap_err(), "bad key");
    }

    /// OpenRouter's 429 hides the useful reason in `error.metadata.raw`; the banner must show that
    /// and the provider name, not the generic "Provider returned error".
    #[test]
    fn a_provider_error_prefers_the_raw_metadata_reason() {
        let body = r#"{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"google/gemma-4-31b-it:free is temporarily rate-limited upstream.","provider_name":"Google AI Studio"}}}"#;
        let error = provider_error(429, body);
        assert!(error.starts_with("HTTP 429: "), "{error}");
        assert!(error.contains("Google AI Studio"), "{error}");
        assert!(error.contains("temporarily rate-limited upstream"), "{error}");
        assert!(!error.contains("Provider returned error"), "{error}");
    }

    /// A plain provider error (no metadata) keeps its own message, after the status.
    #[test]
    fn a_plain_provider_error_keeps_its_message() {
        let body = r#"{"error":{"message":"invalid api key"}}"#;
        assert_eq!(provider_error(401, body), "HTTP 401: invalid api key");
    }

    /// The status stays in front of the message the JSON carried, in the `StatusCode` display the
    /// panel's reader expects (`HTTP 401 Unauthorized: ...`).
    #[test]
    fn a_json_provider_error_keeps_the_status() {
        let status = ureq::http::StatusCode::UNAUTHORIZED;
        let body = r#"{"error":{"message":"invalid api key"}}"#;
        assert_eq!(provider_error(status, body), "HTTP 401 Unauthorized: invalid api key");
    }

    #[test]
    fn an_openrouter_rate_limit_keeps_the_status_and_the_upstream_reason() {
        let status = ureq::http::StatusCode::TOO_MANY_REQUESTS;
        let body = r#"{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"rate-limited upstream.","provider_name":"Google AI Studio"}}}"#;
        assert_eq!(
            provider_error(status, body),
            "HTTP 429 Too Many Requests: Google AI Studio: rate-limited upstream."
        );
    }

    /// An error inside a 200 stream has no status of its own: a numeric `code` that is an HTTP
    /// status stands in for it.
    #[test]
    fn a_stream_error_with_a_numeric_code_gets_the_status() {
        let body = "data: {\"error\":{\"message\":\"slow down\",\"code\":429}}\n";
        let error = read_stream(std::io::Cursor::new(body), &mut |_| {}).unwrap_err();
        assert_eq!(error, "HTTP 429 Too Many Requests: slow down");
    }

    #[test]
    fn a_stream_error_with_a_string_code_keeps_its_message() {
        let body = "data: {\"error\":{\"message\":\"bad key\",\"code\":\"invalid_api_key\"}}\n";
        let error = read_stream(std::io::Cursor::new(body), &mut |_| {}).unwrap_err();
        assert_eq!(error, "bad key");
    }

    /// The stream and the plain chat body read the error the same way as a non-2xx answer: the
    /// upstream reason and the provider name, not "Provider returned error".
    #[test]
    fn an_error_in_a_200_body_prefers_the_raw_metadata_reason() {
        let body = r#"{"error":{"message":"Provider returned error","code":502,"metadata":{"raw":"upstream down","provider_name":"Chutes"}}}"#;
        let expected = "HTTP 502 Bad Gateway: Chutes: upstream down";
        assert_eq!(parse_chat(body).unwrap_err(), expected);
        let stream = format!("data: {body}\n");
        let error = read_stream(std::io::Cursor::new(stream), &mut |_| {}).unwrap_err();
        assert_eq!(error, expected);
    }

    /// A number in `code` that is not an HTTP status is no status.
    #[test]
    fn a_code_outside_the_http_range_is_not_a_status() {
        let body = r#"{"error":{"message":"odd","code":42}}"#;
        assert_eq!(parse_chat(body).unwrap_err(), "odd");
    }

    #[test]
    fn base64_matches_the_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    /// The contract of the streaming reader: the deltas arrive in order, the answer is their join,
    /// and the SSE scaffolding (`event:`, comments, blank lines) is not text.
    #[test]
    fn a_stream_delivers_the_deltas_in_order() {
        let body = "\
: keep-alive\n\
event: message\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\
\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Se\"}}]}\n\
\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"pse\"}}]}\n\
\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" é grave\"}}]}\n\
\n\
data: [DONE]\n";
        let mut deltas = Vec::new();
        let answer = read_stream(std::io::Cursor::new(body), &mut |delta| {
            deltas.push(delta.to_owned())
        })
        .unwrap();
        assert_eq!(deltas, ["Se", "pse", " é grave"]);
        assert_eq!(answer, "Sepse é grave");
    }

    #[test]
    fn a_stream_surfaces_a_provider_error() {
        let body = "data: {\"error\":{\"message\":\"bad key\"}}\n";
        let error = read_stream(std::io::Cursor::new(body), &mut |_| {}).unwrap_err();
        assert_eq!(error, "bad key");
    }

    #[test]
    fn a_provider_that_ignores_stream_sends_the_plain_answer() {
        // One `data:` line holding the whole chat JSON, which is what a gateway does when it does
        // not stream: the client still gets the text.
        let body = "data: {\"choices\":[{\"message\":{\"content\":\"pronto\"}}]}\n";
        let answer = read_stream(std::io::Cursor::new(body), &mut |_| {}).unwrap();
        assert_eq!(answer, "pronto");
    }

    #[test]
    fn an_empty_stream_is_an_error_not_an_empty_answer() {
        let error = read_stream(std::io::Cursor::new("data: [DONE]\n"), &mut |_| {}).unwrap_err();
        assert!(error.contains("without text"), "{error}");
    }

    /// The shared agent is wired to the pure provider: TLS 1.3 suites can only come from
    /// `rustls-rustcrypto`, never from a feature-enabled C backend.
    #[test]
    fn the_shared_agent_is_wired_to_the_pure_provider() {
        let provider = pure_provider();
        assert!(
            provider
                .cipher_suites
                .iter()
                .any(|s| s.suite() == rustls::CipherSuite::TLS13_AES_256_GCM_SHA384)
        );
    }

    /// Every phase of the shared agent has a deadline. Without them a provider that goes quiet
    /// mid-stream leaves the caller blocked until the TCP stack gives up (possibly never).
    #[test]
    fn the_shared_agent_has_deadlines() {
        let timeouts = agent().config().timeouts();
        assert_eq!(timeouts.resolve, Some(RESOLVE_TIMEOUT));
        assert_eq!(timeouts.connect, Some(CONNECT_TIMEOUT));
        assert_eq!(timeouts.send_request, Some(REQUEST_TIMEOUT));
        assert_eq!(timeouts.recv_response, Some(RESPONSE_TIMEOUT));
        assert_eq!(timeouts.recv_body, Some(BODY_TIMEOUT));
    }

    /// A provider that sends the headers and then holds the connection open without a byte of body
    /// must end as an error at the body deadline, not block forever.
    #[test]
    fn a_stream_with_no_body_times_out() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::{Duration, Instant};

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        std::thread::spawn(move || {
            if let Ok((mut socket, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf);
                let _ = socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n");
                let _ = socket.flush();
                std::thread::sleep(Duration::from_secs(3));
            }
        });

        let started = Instant::now();
        let mut response = short_agent(1)
            .post(&format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .send(b"{}".as_slice())
            .expect("headers");
        let error = read_stream(std::io::BufReader::new(response.body_mut().as_reader()), &mut |_| {}).expect_err("no body must time out");
        assert!(started.elapsed() < Duration::from_secs(3), "the deadline stops the wait");
        assert!(!error.is_empty());
    }

    /// A stream that delivered text and then went quiet (no `[DONE]`, no close) keeps the text: the
    /// answer is not thrown away because the provider forgot to close.
    #[test]
    fn a_stream_that_goes_quiet_after_text_keeps_the_text() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::time::{Duration, Instant};

        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"pronto\"}}]}\n\n";
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        std::thread::spawn(move || {
            if let Ok((mut socket, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = socket.read(&mut buf);
                let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n", body.len(), body);
                let _ = socket.write_all(head.as_bytes());
                let _ = socket.flush();
                std::thread::sleep(Duration::from_secs(3));
            }
        });

        let started = Instant::now();
        let mut response = short_agent(1)
            .post(&format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .send(b"{}".as_slice())
            .expect("headers");
        let answer = read_stream(std::io::BufReader::new(response.body_mut().as_reader()), &mut |_| {}).expect("the text arrives before the deadline");
        assert_eq!(answer, "pronto");
        assert!(started.elapsed() < Duration::from_secs(3), "the deadline stops the wait");
    }

    /// An agent with a short body deadline, for the socket tests.
    fn short_agent(body_secs: u64) -> ureq::Agent {
        ureq::Agent::config_builder()
            .timeout_recv_body(Some(Duration::from_secs(body_secs)))
            .build()
            .new_agent()
    }

    /// End to end: the configured agent completes a real TLS handshake. Ignored by default (it
    /// needs the network); run with `cargo test -- --ignored`.
    #[test]
    #[ignore = "network: real TLS handshake with api.github.com"]
    fn the_shared_agent_completes_a_real_handshake() -> Result<(), String> {
        let mut response = agent()
            .get("https://api.github.com/")
            .call()
            .map_err(|e| e.to_string())?;
        response
            .body_mut()
            .read_to_string()
            .map(|_body| ())
            .map_err(|e| e.to_string())
    }

    #[test]
    fn the_store_path_lives_under_the_apps_folder() {
        let app = App {
            id: "TestApp",
            url: "",
        };
        // Path separators differ per OS; the identity folder and file name are what matter.
        let path = Connection::store_path(&app).unwrap();
        assert!(path.to_string_lossy().contains("TestApp"));
        assert!(path.ends_with("ai-connections.json"));
    }

    /// The Go preset points at Go's own base (not Zen, the pay-as-you-go one) and identifies the
    /// app per conversation. Pointing Go at Zen is what makes a Go key bill the wrong account; the
    /// session header is what the Go gateway requires to route a request at all.
    #[test]
    fn the_opencode_go_preset_uses_the_go_base_and_session() {
        let go = provider("opencode-go").expect("the Go preset exists");
        assert_eq!(go.base_url, "https://opencode.ai/inference/go/openai/v1");

        let app = App { id: "LocalMind", url: "" };
        let conn = Connection { id: "conv-7".into(), provider: "opencode-go".into(), label: "Go".into(), base_url: String::new(), model: "deepseek-v4.1-flash".into() };
        let headers = authorize(&app, &conn, "k");
        let session = headers.iter().find(|(key, _)| key == "x-opencode-session").map(|(_, value)| value.clone()).expect("the session header");
        assert_eq!(session.len(), 36, "a UUID, like crypto.randomUUID(): {session}");
        let groups: Vec<&str> = session.split('-').collect();
        assert_eq!(groups.iter().map(|group| group.len()).collect::<Vec<_>>(), [8, 4, 4, 4, 12], "{session}");
        assert!(groups[2].starts_with('4'), "version 4: {session}");
        assert!(groups[3].starts_with(['8', '9', 'a', 'b']), "variant 10xx: {session}");
        assert!(session.chars().filter(|c| *c != '-').all(|c| c.is_ascii_hexdigit()), "{session}");
        assert!(headers.iter().any(|(key, value)| key == "x-opencode-client" && value == "LocalMind"));
        assert!(headers.iter().any(|(key, value)| key == "User-Agent" && value == "LocalMind/1.0"));

        // Two requests get different session ids (the recipe is one per request).
        let other = authorize(&app, &conn, "k");
        let other_session = other.iter().find(|(key, _)| key == "x-opencode-session").map(|(_, value)| value.clone()).expect("session");
        assert_ne!(session, other_session);

        let mut zen = conn.clone();
        zen.provider = "opencode-zen".into();
        assert!(!authorize(&app, &zen, "k").iter().any(|(key, _)| key == "x-opencode-session"));
    }

    /// A connection saved before the Go preset moved still points at the Zen base, which bills the
    /// pay-as-you-go account even though the user pays Go. Loading fixes that; a hand-edited base
    /// that is neither preset's default is left alone.
    #[test]
    fn a_stale_opencode_go_base_moves_to_the_go_base() {
        let mut stale = Connection { id: "go".into(), provider: "opencode-go".into(), label: "Go".into(), base_url: "https://opencode.ai/zen/v1".into(), model: "deepseek-v4.1-flash".into() };
        normalize_connection(&mut stale);
        assert_eq!(stale.base_url, "https://opencode.ai/inference/go/openai/v1");

        let mut edited = stale.clone();
        edited.base_url = "https://gateway.example.com/v1".into();
        normalize_connection(&mut edited);
        assert_eq!(edited.base_url, "https://gateway.example.com/v1", "a custom base is the user's choice");
    }

    /// Gemini's OpenAI-compatible base has no `/models` route (404 live); the native list is one
    /// level up, and its ids drop the `models/` prefix and the non-chat models.
    #[test]
    fn gemini_models_use_the_native_list_and_keep_only_chat_models() {
        let conn = Connection {
            id: "g".into(),
            provider: "gemini".into(),
            label: "Gemini".into(),
            base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
            model: String::new(),
        };
        // The native list lives one level up from the OpenAI-compatible base; the caller appends
        // `/models` to this root.
        assert_eq!(gemini_models_base(&conn), "https://generativelanguage.googleapis.com/v1beta");
        let body = r#"{"models":[
            {"name":"models/gemini-2.5-flash","supportedGenerationMethods":["generateContent","countTokens"]},
            {"name":"models/gemini-embedding-001","supportedGenerationMethods":["embedContent"]},
            {"name":"models/gemini-2.5-pro","supportedGenerationMethods":["generateContent"]}
        ]}"#;
        assert_eq!(parse_gemini_models(body).unwrap(), ["gemini-2.5-flash", "gemini-2.5-pro"]);
    }

    #[test]
    fn a_key_is_never_sent_in_clear_text_off_this_machine() {
        for local in ["https://api.example.com/v1", "http://localhost:11434/v1", "http://127.0.0.1:1234", "http://[::1]:8080/v1", "http://LOCALHOST/v1"] {
            assert_eq!(guard_key(local, "sk-1"), Ok(()), "{local}");
        }
        for remote in ["http://192.168.0.10:11434/v1", "http://api.example.com/v1", "http://localhost@evil.example/v1", "http://127.0.0.1.evil.example/v1"] {
            let error = guard_key(remote, "sk-1").unwrap_err();
            assert!(error.contains("plain http://") && !error.contains("sk-1"), "{remote}: {error}");
        }
        // a server on the network that asks for no key is the user's choice
        assert_eq!(guard_key("http://192.168.0.10:11434/v1", ""), Ok(()));
        assert!(guard_key("ftp://example.com", "").is_err());
        assert!(guard_key("example.com/v1", "sk-1").is_err());
    }

    /// A provider that answers with a redirect gets no second request: the key would follow it.
    #[test]
    fn a_redirect_is_not_followed() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let mut requests = 0;
            listener.set_nonblocking(false).unwrap();
            let (mut stream, _) = listener.accept().unwrap();
            requests += 1;
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf);
            let reply = format!("HTTP/1.1 302 Found
Location: http://127.0.0.1:{port}/elsewhere
Content-Length: 0
Connection: close

");
            stream.write_all(reply.as_bytes()).unwrap();
            drop(stream);
            listener.set_nonblocking(true).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(400));
            if listener.accept().is_ok() {
                requests += 1;
            }
            requests
        });
        let result = agent().get(&format!("http://127.0.0.1:{port}/v1/models")).header("x-goog-api-key", "k").call();
        assert_eq!(server.join().unwrap(), 1, "the redirect was followed");
        assert!(result.is_err() || result.is_ok_and(|r| r.status() == 302));
    }
}
