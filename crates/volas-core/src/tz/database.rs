//! Timezone file grammar, exact-case lookup, and the Rust named-zone registry.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use crate::error::{Result, VolasError};
use super::{Tz, ZoneRules};

/// Error returned when reading a timezone file from a zoneinfo directory.
#[derive(Debug)]
pub enum ZoneReadError {
    InvalidKey(String),
    Io { path: PathBuf, source: std::io::Error },
}

impl fmt::Display for ZoneReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey(msg) => f.write_str(msg),
            Self::Io { path, source } => write!(f, "io error reading {}: {source}", path.display()),
        }
    }
}

impl std::error::Error for ZoneReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidKey(_) => None,
            Self::Io { source, .. } => Some(source),
        }
    }
}

#[derive(Default)]
struct Registry {
    loaded: RwLock<HashMap<String, Arc<ZoneRules>>>,
    load: Mutex<()>,
}

pub fn valid_key(key: &str) -> bool {
    !key.is_empty() && !key.contains('\\') && !key.contains('\0')
        && key.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
}

pub(super) fn load(key: &str) -> Result<Tz> {
    if !valid_key(key) { return Err(VolasError::Value(format!("invalid timezone key {key:?}"))); }
    // Named lookups retain the first successful load for the entire process.
    // Explicit from_tzif calls compile independent rules and never enter here.
    static NAMED: OnceLock<Registry> = OnceLock::new();
    load_once(NAMED.get_or_init(Registry::default), key, || read(key)).map(Tz::Named)
}

fn load_once(registry: &Registry, key: &str, read: impl FnOnce() -> Result<Arc<ZoneRules>>) -> Result<Arc<ZoneRules>> {
    if let Some(rules) = registry.loaded.read().unwrap_or_else(|p| p.into_inner()).get(key) {
        return Ok(rules.clone());
    }
    // Serialize misses without blocking concurrent cache hits during IO and compilation.
    let _loading = registry.load.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(rules) = registry.loaded.read().unwrap_or_else(|p| p.into_inner()).get(key) {
        return Ok(rules.clone());
    }
    let rules = read()?;
    registry.loaded.write().unwrap_or_else(|p| p.into_inner()).insert(key.to_string(), rules.clone());
    Ok(rules)
}

fn read(key: &str) -> Result<Arc<ZoneRules>> {
    read_from(&directories(std::env::var_os("TZDIR")), key)
}

fn read_from(dirs: &[std::path::PathBuf], key: &str) -> Result<Arc<ZoneRules>> {
    for path in dirs {
        match read_zone_file(path, key) {
            Ok(Some(ZoneFile { bytes, release })) => {
                return ZoneRules::load(key, bytes, path.to_string_lossy().into_owned(), release);
            }
            Ok(None) => continue,
            Err(ZoneReadError::InvalidKey(msg)) => return Err(VolasError::Value(msg)),
            Err(ZoneReadError::Io { path, source }) => {
                return Err(VolasError::Value(format!(
                    "failed to read timezone file {}: {source}",
                    path.display()
                )));
            }
        }
    }
    Err(VolasError::Value(format!("unknown timezone {key:?}")))
}

fn exact_file(root: &Path, key: &str) -> std::result::Result<Option<PathBuf>, ZoneReadError> {
    let mut current = root.to_path_buf();
    let mut parts = key.split('/').peekable();
    while let Some(part) = parts.next() {
        let entries = match std::fs::read_dir(&current) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(ZoneReadError::Io { path: current, source: err }),
        };
        let mut found = None;
        for entry in entries {
            let entry = entry.map_err(|err| ZoneReadError::Io { path: current.clone(), source: err })?;
            if entry.file_name() == part {
                found = Some(entry.path());
                break;
            }
        }
        let Some(next) = found else {
            return Ok(None);
        };
        current = next;
        if parts.peek().is_some() && !current.is_dir() {
            return Ok(None);
        }
    }
    Ok(current.is_file().then_some(current))
}

fn directories(override_path: Option<std::ffi::OsString>) -> Vec<std::path::PathBuf> {
    match override_path {
        Some(path) => vec![std::path::PathBuf::from(path)],
        None => ["/usr/share/zoneinfo", "/usr/lib/zoneinfo", "/usr/share/lib/zoneinfo", "/etc/zoneinfo"]
            .iter().map(std::path::PathBuf::from).collect(),
    }
}

pub struct ZoneFile {
    pub bytes: Vec<u8>,
    pub release: Option<String>,
}

pub fn parse_release(text: &str) -> Option<&str> {
    text.lines().find_map(|line| line.strip_prefix("# version "))?
        .split_whitespace().next()
}

pub fn read_zone_file(root: &std::path::Path, key: &str) -> std::result::Result<Option<ZoneFile>, ZoneReadError> {
    if !valid_key(key) {
        return Err(ZoneReadError::InvalidKey(format!("invalid timezone key {key:?}")));
    }
    let Some(file) = exact_file(root, key)? else {
        return Ok(None);
    };
    let bytes = match std::fs::read(&file) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(ZoneReadError::Io { path: file, source: err }),
    };
    let release = std::fs::read_to_string(root.join("tzdata.zi")).ok()
        .and_then(|text| parse_release(&text).map(str::to_owned));
    Ok(Some(ZoneFile { bytes, release }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, atomic::{AtomicUsize, Ordering}};

    fn fixture_rules(key: &str) -> Arc<ZoneRules> {
        let bytes = super::super::tests_tzif::fixture(0, &[], &[(0, false, 0)], b"UTC\0", "");
        ZoneRules::load(key, bytes, "test".into(), None).unwrap()
    }

    #[test]
    fn concurrent_first_load_initializes_once_and_shares_the_arc() {
        let registry = Registry::default();
        let barrier = Barrier::new(8);
        let reads = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8).map(|_| scope.spawn(|| {
                barrier.wait();
                load_once(&registry, "Test/Concurrent", || {
                    reads.fetch_add(1, Ordering::Relaxed);
                    Ok(fixture_rules("Test/Concurrent"))
                }).unwrap()
            })).collect();
            let rules: Vec<_> = handles.into_iter().map(|handle| handle.join().unwrap()).collect();
            assert!(rules.iter().all(|rule| Arc::ptr_eq(&rules[0], rule)));
        });
        assert_eq!(reads.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn failed_initialization_can_retry_and_success_never_reloads() {
        let registry = Registry::default();
        assert!(load_once(&registry, "Test/Retry", || Err(VolasError::Value("unavailable".into()))).is_err());
        let first = load_once(&registry, "Test/Retry", || Ok(fixture_rules("Test/Retry"))).unwrap();
        let second = load_once(&registry, "Test/Retry", || panic!("cached name must not read its source")).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn parsed_names_retain_first_rules_and_ignore_explicit_byte_loads() {
        let bytes = super::super::tests_tzif::fixture(0, &[], &[(1, false, 0)], b"TEST\0", "");
        let supplied = Tz::from_tzif("Etc/UTC", bytes.clone(), "test".into(), None).unwrap();
        assert_eq!(supplied.offset_secs_at(0), 1);
        let Tz::Named(first) = Tz::parse("Etc/UTC").unwrap() else { panic!() };
        assert_eq!(Tz::Named(first.clone()).offset_secs_at(0), 0);
        let Tz::Named(second) = Tz::parse("Etc/UTC").unwrap() else { panic!() };
        assert!(Arc::ptr_eq(&first, &second));

        // Explicit bytes under the same key describe an independent snapshot.
        let supplied = Tz::from_tzif("Etc/UTC", bytes, "test".into(), None).unwrap();
        assert_eq!(supplied.offset_secs_at(0), 1);
        let Tz::Named(third) = Tz::parse("Etc/UTC").unwrap() else { panic!() };
        assert!(Arc::ptr_eq(&first, &third));
        assert_eq!(Tz::Named(third).offset_secs_at(0), 0);
    }

    #[test]
    fn keys_stay_inside_the_data_directory() {
        for key in ["", "/etc/passwd", "../UTC", "a/../UTC", "a/./UTC", "a//UTC", "UTC/", "a\\UTC", "a\0UTC"] {
            assert!(!valid_key(key), "{key:?}");
            assert!(load(key).is_err());
            assert!(read_zone_file(Path::new("."), key).is_err());
        }
        assert!(valid_key("America/New_York"));
        assert!(load("Not/A_Timezone").is_err());
        assert_eq!(directories(Some("/custom/zoneinfo".into())), [std::path::PathBuf::from("/custom/zoneinfo")]);
        assert_eq!(directories(None)[0], Path::new("/usr/share/zoneinfo"));
    }

    #[test]
    fn version_is_optional_and_read_from_the_selected_directory() {
        let temp = std::env::temp_dir().join(format!("volas-tz-version-{}", std::process::id()));
        std::fs::create_dir_all(&temp).unwrap();
        std::fs::write(temp.join("UTC"), b"fixture").unwrap();
        assert_eq!(read_zone_file(&temp, "UTC").unwrap().unwrap().release, None);
        std::fs::write(temp.join("tzdata.zi"), "# source\n# version 2026b   fields\n# version ignored\n").unwrap();
        assert_eq!(read_zone_file(&temp, "UTC").unwrap().unwrap().release.as_deref(), Some("2026b"));
        std::fs::write(temp.join("tzdata.zi"), "# unknown\n").unwrap();
        assert_eq!(read_zone_file(&temp, "UTC").unwrap().unwrap().release, None);
        std::fs::remove_dir_all(temp).unwrap();
    }

    #[test]
    fn non_canonical_case_aliases_are_refused() {
        for alias in ["america/new_york", "AMERICA/NEW_YORK", "America/new_york"] {
            let err = load(alias).unwrap_err().to_string();
            assert!(err.contains("unknown timezone"), "{alias:?} -> {err}");
        }
        assert!(load("America/New_York").is_ok());
    }

    #[test]
    fn exact_file_and_registry_reject_case_aliases_and_non_files() {
        let temp = std::env::temp_dir().join(format!("volas-tz-exact-{}", std::process::id()));
        let missing = temp.join("does-not-exist");
        let root = temp.join("zoneinfo");
        std::fs::create_dir_all(root.join("America")).unwrap();
        let tzif = super::super::tests_tzif::fixture(0, &[], &[(0, false, 0)], b"UTC\0", "");
        std::fs::write(root.join("America/New_York"), &tzif).unwrap();
        std::fs::write(root.join("UTC"), &tzif).unwrap();
        std::fs::write(root.join("tzdata.zi"), "# version 2026b\n").unwrap();

        let dirs = [missing, root.clone()];
        let registry = Registry::default();
        for bad in ["america/new_york", "America/new_york", "AMERICA/NEW_YORK", "utc", "America", "UTC/x"] {
            let err = load_once(&registry, bad, || read_from(&dirs, bad)).unwrap_err().to_string();
            assert!(err.contains("unknown timezone"), "{bad:?} -> {err}");
        }
        assert_eq!(registry.loaded.read().unwrap().len(), 0);

        let canonical = load_once(&registry, "America/New_York", || read_from(&dirs, "America/New_York")).unwrap();
        assert_eq!(canonical.key(), "America/New_York");
        assert_eq!(canonical.version(), Some("2026b"));
        assert_eq!(registry.loaded.read().unwrap().len(), 1);

        // 16 distinct case aliases leave the registry size unchanged.
        for mask in 1u8..=16 {
            let mut bytes = b"America/New_York".to_vec();
            for (bit, byte) in bytes.iter_mut().enumerate().take(5) {
                if mask & (1 << bit) != 0 {
                    *byte = if byte.is_ascii_lowercase() {
                        byte.to_ascii_uppercase()
                    } else {
                        byte.to_ascii_lowercase()
                    };
                }
            }
            let alias = String::from_utf8(bytes).unwrap();
            assert!(load_once(&registry, &alias, || read_from(&dirs, &alias)).is_err());
        }
        assert_eq!(registry.loaded.read().unwrap().len(), 1);
        std::fs::remove_dir_all(temp).unwrap();
    }
}
