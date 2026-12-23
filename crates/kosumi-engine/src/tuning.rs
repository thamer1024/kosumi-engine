//! Settings measured for this machine and model (round 9): saved by the
//! `benchmark` action with `save` as a KataGo config file whose comments say what was measured,
//! and read at start between the config files and `-override-config`, so that they replace an
//! app's template config but not what the app overrides (decided 2026-12-21). Not in
//! KataGo, whose `benchmark -tune` and `genconfig` leave the numbers to be copied into a config
//! by hand (DIFFERENCES.md).

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::config::{Config, ConfigError};
use crate::engine::{ENGINE_NAME, ENGINE_VERSION};
use crate::nn::backend::BackendKind;

/// The folder under `homeDataDir` that holds the saved settings.
const TUNING_DIR: &str = "kosumi/tuning";

/// The comment line naming the machine, the model and the engine a file was measured with.
const FOR_PREFIX: &str = "# for: ";

/// Hex digits of the fingerprint's hash in a file name: enough to tell the few machines that
/// share a `homeDataDir` apart, short enough to read.
const HASH_DIGITS: usize = 12;

/// The KataGo analysis config's name of the search threads, which a saved file uses, and the
/// name the analysis engine reads it as (`Config::apply_alias`).
const SEARCH_THREADS_KEYS: (&str, &str) = ("numSearchThreadsPerAnalysisThread", "numSearchThreads");

/// Whether the engine started with settings measured here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TuningState {
    /// Settings measured on this machine with this model and engine are in use.
    Saved,
    /// Nothing was measured for this model: the engine runs on its defaults.
    None,
    /// Settings were measured for this model, but on another machine, OS or engine version:
    /// they are not used, and measuring again is advised.
    Stale,
}

impl TuningState {
    /// The state as the start's result names it: `saved`, `none` or `stale`.
    pub fn label(self) -> &'static str {
        match self {
            Self::Saved => "saved",
            Self::None => "none",
            Self::Stale => "stale",
        }
    }
}

/// The settings measured for the main model, as found at start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tuning {
    /// Whether they are in use.
    pub state: TuningState,
    /// The file in use when [`TuningState::Saved`], the one found when [`TuningState::Stale`].
    pub file: Option<PathBuf>,
}

/// What a saved file must have been measured on to be used: the engine and its version, the
/// OS and its version, the CPU's threads, the memory, the model file's name and size, and the
/// backend asked for. The GPU is not in it, being known only once a backend starts.
pub(crate) fn fingerprint(model: &Path, backend: BackendKind) -> String {
    let size = std::fs::metadata(model).map_or(0, |m| m.len());
    let cores = std::thread::available_parallelism().map_or(0, std::num::NonZero::get);
    format!(
        "{ENGINE_NAME} {ENGINE_VERSION} | {} {} {} | {cores} threads | {} MB | model {} {size} \
         bytes | backend {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        os_version(),
        system_memory() / (1024 * 1024),
        file_name(model),
        backend.label()
    )
}

/// The saved settings for `model` under `home`, checked against `fingerprint`.
pub(crate) fn find(home: &Path, model: &Path, fingerprint: &str) -> Tuning {
    let dir = home.join(TUNING_DIR);
    let stem = model_stem(model);
    let path = dir.join(saved_name(&stem, fingerprint));
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    if measured_for(&text) == Some(fingerprint) {
        return Tuning {
            state: TuningState::Saved,
            file: Some(path),
        };
    }
    match others_for(&dir, &stem).into_iter().next() {
        Some(other) => Tuning {
            state: TuningState::Stale,
            file: Some(other),
        },
        None => Tuning {
            state: TuningState::None,
            file: None,
        },
    }
}

/// Layers the settings saved for `model` under `home` over the config files read into `config`,
/// before `-override-config` is applied, where they were measured on this machine
/// ([`fingerprint`]); a file measured elsewhere is left unused.
///
/// # Errors
///
/// The saved file cannot be read or parsed.
pub(crate) fn apply_saved(
    config: &mut Config,
    home: &Path,
    model: &Path,
    backend: BackendKind,
) -> Result<Tuning, ConfigError> {
    let tuning = find(home, model, &fingerprint(model, backend));
    if let (TuningState::Saved, Some(path)) = (tuning.state, &tuning.file) {
        let saved = read(path, config)?;
        config.override_with(saved);
    }
    Ok(tuning)
}

/// Saves `settings`, measured by `benchmark` with `tune: "all"`, for `model` on this machine
/// under `home`, with `comments` on what was measured, and removes the files of the same model
/// measured elsewhere, so that one file remains. The file is written beside and renamed, so
/// that a start never reads half of it.
///
/// # Errors
///
/// The folder or the file cannot be written.
pub(crate) fn save(
    home: &Path,
    model: &Path,
    backend: BackendKind,
    comments: &[String],
    settings: &[(String, String)],
) -> std::io::Result<PathBuf> {
    let fingerprint = fingerprint(model, backend);
    let dir = home.join(TUNING_DIR);
    std::fs::create_dir_all(&dir)?;
    let stem = model_stem(model);
    let path = dir.join(saved_name(&stem, &fingerprint));
    let unix_seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let text = saved_text(&fingerprint, unix_seconds, comments, settings);
    let partial = path.with_extension("cfg.partial");
    std::fs::write(&partial, text)?;
    std::fs::rename(&partial, &path)?;
    for old in others_for(&dir, &stem) {
        if old != path {
            // One that cannot be removed is found again as stale, which does no harm.
            let _ = std::fs::remove_file(old);
        }
    }
    Ok(path)
}

/// The text of a saved file: a KataGo config whose comments say what was measured.
fn saved_text(
    fingerprint: &str,
    unix_seconds: u64,
    comments: &[String],
    settings: &[(String, String)],
) -> String {
    let mut text = format!(
        "# {ENGINE_NAME}: settings measured for this machine and model by the benchmark action \
         (tune all), {} UTC. They are read between the config files and -override-config.\n\
         {FOR_PREFIX}{fingerprint}\n",
        utc_date_time(unix_seconds)
    );
    for comment in comments.iter().flat_map(|c| c.lines()) {
        text.push_str(&format!("# {comment}\n"));
    }
    for (key, value) in settings {
        text.push_str(&format!("{key} = {value}\n"));
    }
    text
}

/// Seconds since the Unix epoch as `YYYY-MM-DD hh:mm`, in UTC. Howard Hinnant's
/// `civil_from_days`.
fn utc_date_time(unix_seconds: u64) -> String {
    const SECONDS_PER_DAY: u64 = 86_400;
    const DAYS_PER_ERA: u64 = 146_097;
    // Days from 0000-03-01 to 1970-01-01.
    const EPOCH_SHIFT: u64 = 719_468;
    let days = unix_seconds / SECONDS_PER_DAY + EPOCH_SHIFT;
    let secs = unix_seconds % SECONDS_PER_DAY;
    let era = days / DAYS_PER_ERA;
    let doe = days - era * DAYS_PER_ERA;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}",
        secs / 3600,
        secs % 3600 / 60
    )
}

/// Reads a saved file for [`Config::override_with`], naming its search threads as `files`
/// does so that both names never meet (KataGo's `apply_alias` refuses that).
///
/// # Errors
///
/// The file cannot be read or parsed.
pub(crate) fn read(path: &Path, files: &Config) -> Result<Config, ConfigError> {
    let mut saved = Config::from_file(path)?;
    let (analysis, engine) = SEARCH_THREADS_KEYS;
    if files.contains(engine) {
        saved.apply_alias(analysis, engine)?;
    }
    Ok(saved)
}

/// The file name of `stem`'s settings measured on `fingerprint`.
fn saved_name(stem: &str, fingerprint: &str) -> String {
    let hash: String = Sha256::digest(fingerprint.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!("{stem}-{}.cfg", &hash[..HASH_DIGITS])
}

/// The fingerprint a saved file's comment names.
fn measured_for(text: &str) -> Option<&str> {
    text.lines()
        .find_map(|line| line.strip_prefix(FOR_PREFIX))
        .map(str::trim)
}

/// The saved files of `stem` in `dir`, whatever they were measured on, sorted by name.
fn others_for(dir: &Path, stem: &str) -> Vec<PathBuf> {
    let prefix = format!("{stem}-");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let name = file_name(p);
            name.strip_prefix(&prefix)
                .and_then(|rest| rest.strip_suffix(".cfg"))
                .is_some_and(|hash| {
                    hash.len() == HASH_DIGITS && hash.bytes().all(|b| b.is_ascii_hexdigit())
                })
        })
        .collect();
    found.sort();
    found
}

/// A path's file name, or empty.
fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The model's file name without `.gz` and then `.bin` or `.txt`.
fn model_stem(model: &Path) -> String {
    let name = file_name(model);
    let name = name.strip_suffix(".gz").unwrap_or(&name);
    let name = name
        .strip_suffix(".bin")
        .or_else(|| name.strip_suffix(".txt"))
        .unwrap_or(name);
    name.to_owned()
}

/// The OS's version: macOS's and iOS's as Foundation gives it (with the Metal feature), the
/// kernel's on Linux and Android; empty elsewhere, where the engine's version still changes
/// the fingerprint when the engine does.
fn os_version() -> String {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        objc2_foundation::NSProcessInfo::processInfo()
            .operatingSystemVersionString()
            .to_string()
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    }
    #[cfg(not(any(
        all(target_vendor = "apple", feature = "metal"),
        target_os = "linux",
        target_os = "android"
    )))]
    {
        String::new()
    }
}

/// The physical memory in bytes: Foundation's on Apple's systems (with the Metal feature),
/// `/proc/meminfo`'s on Linux and Android; 0 elsewhere.
fn system_memory() -> u64 {
    #[cfg(all(target_vendor = "apple", feature = "metal"))]
    {
        objc2_foundation::NSProcessInfo::processInfo().physicalMemory()
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| mem_total(&text))
            .unwrap_or(0)
    }
    #[cfg(not(any(
        all(target_vendor = "apple", feature = "metal"),
        target_os = "linux",
        target_os = "android"
    )))]
    {
        0
    }
}

/// `MemTotal` of `/proc/meminfo`, in bytes.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", test)),
    expect(dead_code, reason = "read only where /proc/meminfo is")
)]
fn mem_total(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kb.checked_mul(1024)
}

#[cfg(test)]
#[path = "tuning_tests.rs"]
mod tests;
