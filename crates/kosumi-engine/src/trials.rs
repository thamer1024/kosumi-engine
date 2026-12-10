//! A record, kept between runs, of the backends whose start stopped the process: a library
//! that does not match its driver can crash inside NVIDIA's code, which takes the caller's
//! process with it, since the engine runs inside it. Before [`crate::BackendKind::Auto`] tries
//! a GPU backend it writes the backend's name to the record, and clears it once the try ends,
//! whether the backend started or failed cleanly. A name still there at the next start means
//! the last start stopped during that try (a crash, or the program closed during a long first
//! start such as TensorRT building its engine). Such a backend is passed over, and reported at
//! every start, until the libraries it would load change, the engine is updated, or the caller
//! asks to try again (DIFFERENCES.md). Not in KataGo, which runs one backend in a process of
//! its own.
//!
//! The record is best effort: where it cannot be read or written, every backend is tried.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

/// The record's file name, in `homeDataDir`.
const FILE_NAME: &str = "kosumi-engine-backend-trials.json";

/// A backend whose start stopped the process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stopped {
    /// The backend, as [`crate::nn::backend::BackendKind::label`] names it.
    pub backend: String,
    /// When that start began, in seconds since the Unix epoch.
    pub since_unix_secs: u64,
    /// The [`fingerprint`] of the libraries then.
    fingerprint: String,
}

/// The record in `homeDataDir`, read at start.
#[derive(Debug)]
pub(crate) struct Trials {
    path: PathBuf,
    stopped: Vec<Stopped>,
    fingerprint: String,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl Trials {
    /// Reads the record in `home_data_dir`. A try left from the last start becomes a stopped
    /// backend. Stopped backends whose libraries have changed since (by `fingerprint`), and all
    /// of them when `retry`, are tried again.
    pub(crate) fn open(home_data_dir: &Path, fingerprint: String, retry: bool) -> Self {
        let path = home_data_dir.join(FILE_NAME);
        let saved: Value = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let read = |v: &Value| -> Option<Stopped> {
            Some(Stopped {
                backend: v.get("backend")?.as_str()?.to_owned(),
                since_unix_secs: v.get("since")?.as_u64()?,
                fingerprint: v.get("fingerprint")?.as_str()?.to_owned(),
            })
        };
        let mut stopped: Vec<Stopped> = saved
            .get("stopped")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(read).collect())
            .unwrap_or_default();
        if let Some(trying) = saved.get("trying").and_then(read)
            && !stopped.iter().any(|s| s.backend == trying.backend)
        {
            stopped.push(trying);
        }
        stopped.retain(|s| !retry && s.fingerprint == fingerprint);
        let trials = Self {
            path,
            stopped,
            fingerprint,
        };
        trials.save(None);
        trials
    }

    /// The record of `backend` stopping the process, if it did.
    pub(crate) fn stopped(&self, backend: &str) -> Option<&Stopped> {
        self.stopped.iter().find(|s| s.backend == backend)
    }

    /// Notes that `backend` is being tried, before it is.
    pub(crate) fn begin(&self, backend: &str) {
        self.save(Some(backend));
    }

    /// Notes that the try has ended, started or failed.
    pub(crate) fn end(&self) {
        self.save(None);
    }

    fn save(&self, trying: Option<&str>) {
        let entry = |s: &Stopped| json!({"backend": s.backend, "since": s.since_unix_secs, "fingerprint": s.fingerprint});
        let mut value = json!({
            "stopped": self.stopped.iter().map(entry).collect::<Vec<_>>(),
        });
        if let Some(b) = trying {
            value["trying"] =
                json!({"backend": b, "since": now(), "fingerprint": self.fingerprint});
        }
        // Written whole and flushed before the try, so that a crash right after leaves it.
        let write = || -> std::io::Result<()> {
            if let Some(dir) = self.path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let tmp = self.path.with_extension("json.tmp");
            let file = std::fs::File::create(&tmp)?;
            serde_json::to_writer(&file, &value)?;
            file.sync_all()?;
            std::fs::rename(&tmp, &self.path)
        };
        // Best effort: without a record, every backend is tried each time.
        let _ = write();
    }
}

/// The libraries a GPU backend would load, by name, in the order the system looks for them.
#[cfg(windows)]
const LIBRARIES: &[&str] = &[
    "nvcuda.dll",
    "nvinfer_10.dll",
    "nvonnxparser_10.dll",
    "cublas64_13.dll",
    "nvrtc64_130_0.dll",
    "cudnn64_9.dll",
    "vulkan-1.dll",
];
#[cfg(not(windows))]
const LIBRARIES: &[&str] = &[
    "libcuda.so.1",
    "libnvinfer.so.10",
    "libnvonnxparser.so.10",
    "libcublas.so.13",
    "libnvrtc.so.13",
    "libcudnn.so.9",
    "libvulkan.so.1",
];

/// The folders the system looks in for libraries, after `dir` and the executable's.
fn library_dirs(dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = dir.map(Path::to_path_buf).into_iter().collect();
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    {
        dirs.push(exe_dir);
    }
    let path_var = if cfg!(windows) {
        "PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    if cfg!(windows)
        && let Some(root) = std::env::var_os("SystemRoot")
    {
        dirs.push(PathBuf::from(root).join("System32"));
    }
    if let Some(paths) = std::env::var_os(path_var) {
        dirs.extend(std::env::split_paths(&paths));
    }
    if !cfg!(windows) {
        for d in [
            "/usr/lib/wsl/lib",
            "/lib/x86_64-linux-gnu",
            "/usr/lib/x86_64-linux-gnu",
            "/lib/aarch64-linux-gnu",
            "/usr/lib/aarch64-linux-gnu",
            "/lib64",
            "/usr/lib64",
        ] {
            dirs.push(PathBuf::from(d));
        }
    }
    dirs
}

/// What changes when the GPU's libraries do: this engine's version, then for each library of
/// [`LIBRARIES`], the first file of that name in the folders the system looks in, with its
/// size and time of change (a driver update or a new runtime changes them).
#[must_use]
pub(crate) fn fingerprint(dir: Option<&Path>) -> String {
    let dirs = library_dirs(dir);
    let mut parts = vec![env!("CARGO_PKG_VERSION").to_owned()];
    for name in LIBRARIES {
        let found = dirs.iter().map(|d| d.join(name)).find_map(|p| {
            let meta = std::fs::metadata(&p).ok()?;
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());
            Some(format!("{}:{}:{modified}", p.display(), meta.len()))
        });
        parts.push(format!("{name}={}", found.unwrap_or_default()));
    }
    parts.join(";")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../build/tmp")
            .join(format!("trials-{name}-{}", std::process::id()))
    }

    #[test]
    fn a_try_left_unfinished_is_a_stop() {
        let d = dir("left");
        let t = Trials::open(&d, "f1".to_owned(), false);
        assert!(t.stopped("TensorRT").is_none());
        t.begin("TensorRT");
        // The process stops here; the next start reads the record.
        let t = Trials::open(&d, "f1".to_owned(), false);
        assert_eq!(
            t.stopped("TensorRT").map(|s| s.backend.as_str()),
            Some("TensorRT")
        );
        assert!(t.stopped("CUDA").is_none());
        // Reported again at the next start, while nothing has changed.
        let t = Trials::open(&d, "f1".to_owned(), false);
        assert!(t.stopped("TensorRT").is_some());
    }

    #[test]
    fn a_try_that_ends_is_not_a_stop() {
        let d = dir("ended");
        let t = Trials::open(&d, "f1".to_owned(), false);
        t.begin("CUDA");
        t.end();
        let t = Trials::open(&d, "f1".to_owned(), false);
        assert!(t.stopped("CUDA").is_none());
    }

    #[test]
    fn changed_libraries_or_a_retry_try_again() {
        let d = dir("again");
        Trials::open(&d, "f1".to_owned(), false).begin("TensorRT");
        assert!(
            Trials::open(&d, "f2".to_owned(), false)
                .stopped("TensorRT")
                .is_none()
        );
        Trials::open(&d, "f1".to_owned(), false).begin("TensorRT");
        assert!(
            Trials::open(&d, "f1".to_owned(), true)
                .stopped("TensorRT")
                .is_none()
        );
    }

    #[test]
    fn an_unwritable_place_tries_everything() {
        let t = Trials::open(Path::new("/proc/no-such-dir"), "f".to_owned(), false);
        t.begin("CUDA");
        assert!(t.stopped("CUDA").is_none());
    }

    #[test]
    fn the_fingerprint_names_the_engine_and_the_libraries() {
        let f = fingerprint(None);
        assert!(f.starts_with(env!("CARGO_PKG_VERSION")));
        assert_eq!(f.split(';').count(), 1 + LIBRARIES.len());
    }
}
