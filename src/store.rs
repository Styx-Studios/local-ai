//! Where the connections file and the keys live: the one place both are resolved.
//!
//! Normally the connections file is `<data dir>/<app id>/ai-connections.json` and each key is an
//! entry in the OS keychain (service = app id). With [`TEST_DIR_VAR`] set to a non-empty path, both
//! move into that folder: `ai-connections.json` and `keys.json` (the keys in plain text, for tests
//! only), and the OS keychain is never opened. That is how a test drives a real build of an app
//! without reading or changing the user's setup.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The environment variable that moves the connections file and the keys into a test folder.
pub const TEST_DIR_VAR: &str = "LOCAL_AI_TEST_DIR";

const CONNECTIONS_FILE: &str = "ai-connections.json";
const KEYS_FILE: &str = "keys.json";

/// The test folder, when [`TEST_DIR_VAR`] names one by an absolute path. A relative path is
/// ignored (it would depend on the working directory), with a warning in the log; an active test
/// folder is logged once too, since the keys are written there in plain text.
pub fn test_dir() -> Option<PathBuf> {
    let resolved = resolve_test_dir(std::env::var_os(TEST_DIR_VAR));
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| match &resolved {
        Ok(Some(dir)) => {
            log::warn!("{TEST_DIR_VAR} is set: AI connections and keys go to {} (keys in plain text, for tests only)", dir.display());
        }
        Ok(None) => {}
        Err(relative) => log::warn!("{TEST_DIR_VAR} is ignored: {} is not an absolute path", relative.display()),
    });
    resolved.ok().flatten()
}

/// [`test_dir`] for a given value of the variable: unset or empty is none, an absolute path is the
/// folder, a relative one is an error (ignored by the caller).
fn resolve_test_dir(value: Option<std::ffi::OsString>) -> Result<Option<PathBuf>, PathBuf> {
    match value.filter(|value| !value.is_empty()).map(PathBuf::from) {
        Some(dir) if dir.is_absolute() => Ok(Some(dir)),
        Some(relative) => Err(relative),
        None => Ok(None),
    }
}

/// Where `app_id`'s connections file lives, for the given test folder.
pub(crate) fn connections_path(test_dir: Option<&Path>, app_id: &str) -> Option<PathBuf> {
    match test_dir {
        Some(dir) => Some(dir.join(CONNECTIONS_FILE)),
        None => dirs::data_dir().map(|data| data.join(app_id).join(CONNECTIONS_FILE)),
    }
}

/// One secret: an OS keychain entry, or a line of `keys.json` in the test folder.
pub(crate) enum Vault {
    System(keyring::Entry),
    File { path: PathBuf, name: String },
}

impl Vault {
    /// The secret `user` of `service`, for the given test folder.
    pub(crate) fn open(test_dir: Option<&Path>, service: &str, user: &str) -> Result<Vault, String> {
        match test_dir {
            Some(dir) => Ok(Vault::File { path: dir.join(KEYS_FILE), name: format!("{service}/{user}") }),
            None => keyring::Entry::new(service, user).map(Vault::System).map_err(|e| e.to_string()),
        }
    }

    /// The secret's text; empty when there is none.
    pub(crate) fn read(&self) -> Result<String, String> {
        match self {
            Vault::System(entry) => match entry.get_password() {
                Ok(raw) => Ok(raw),
                Err(keyring::Error::NoEntry) => Ok(String::new()),
                Err(e) => Err(e.to_string()),
            },
            Vault::File { path, name } => Ok(read_keys(path)?.remove(name).unwrap_or_default()),
        }
    }

    pub(crate) fn write(&self, secret: &str) -> Result<(), String> {
        match self {
            Vault::System(entry) => entry.set_password(secret).map_err(|e| e.to_string()),
            Vault::File { path, name } => {
                let mut keys = read_keys(path)?;
                keys.insert(name.clone(), secret.to_owned());
                write_keys(path, &keys)
            }
        }
    }

    /// Removes the secret; one that isn't there is fine.
    pub(crate) fn delete(&self) -> Result<(), String> {
        match self {
            Vault::System(entry) => match entry.delete_credential() {
                Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
                Err(e) => Err(e.to_string()),
            },
            Vault::File { path, name } => {
                let mut keys = read_keys(path)?;
                if keys.remove(name).is_none() {
                    return Ok(());
                }
                write_keys(path, &keys)
            }
        }
    }
}

/// `keys.json`: a missing file is no keys; a broken one is an error.
fn read_keys(path: &Path) -> Result<BTreeMap<String, String>, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Writes `keys.json` through a sibling renamed over it.
fn write_keys(path: &Path, keys: &BTreeMap<String, String>) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let text = serde_json::to_string_pretty(keys).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("local-ai-store-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn only_an_absolute_test_folder_counts() {
        let absolute = std::env::temp_dir().join("local-ai-test");
        assert_eq!(resolve_test_dir(Some(absolute.clone().into_os_string())), Ok(Some(absolute)));
        assert_eq!(resolve_test_dir(Some("relative/dir".into())), Err(PathBuf::from("relative/dir")));
        assert_eq!(resolve_test_dir(Some(".".into())), Err(PathBuf::from(".")));
        assert_eq!(resolve_test_dir(Some("".into())), Ok(None));
        assert_eq!(resolve_test_dir(None), Ok(None));
    }

    #[test]
    fn a_test_folder_holds_the_connections_file() {
        let dir = temp("path");
        assert_eq!(connections_path(Some(&dir), "LocalTest"), Some(dir.join("ai-connections.json")));
        let normal = connections_path(None, "LocalTest").expect("a data dir");
        assert!(normal.ends_with(Path::new("LocalTest").join("ai-connections.json")));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_test_vault_keeps_its_keys_in_the_folder() {
        let dir = temp("vault");
        let a = Vault::open(Some(&dir), "LocalTest", "ai-connection-a").expect("vault");
        let b = Vault::open(Some(&dir), "LocalOld", "ai-connection-a").expect("vault");
        assert_eq!(a.read(), Ok(String::new()));
        a.write(r#"{"k":"v\"\\"}"#).expect("written");
        assert_eq!(a.read().as_deref(), Ok(r#"{"k":"v\"\\"}"#));
        assert_eq!(b.read(), Ok(String::new()), "another service is another entry");
        a.delete().expect("deleted");
        a.delete().expect("deleting nothing is fine");
        assert_eq!(a.read(), Ok(String::new()));
        let files: Vec<_> = std::fs::read_dir(&dir).expect("dir").filter_map(|e| e.ok()).map(|e| e.file_name()).collect();
        assert_eq!(files, vec![std::ffi::OsString::from("keys.json")]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_broken_keys_file_is_an_error() {
        let dir = temp("broken");
        std::fs::write(dir.join("keys.json"), "not json").expect("written");
        let vault = Vault::open(Some(&dir), "LocalTest", "x").expect("vault");
        assert!(vault.read().is_err());
        assert!(vault.write("k").is_err(), "nothing is overwritten");
        let _ = std::fs::remove_dir_all(dir);
    }
}
