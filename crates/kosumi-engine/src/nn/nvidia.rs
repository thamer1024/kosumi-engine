//! Finding NVIDIA's runtime libraries (TensorRT, cuBLAS, cuDNN, NVRTC) when the engine starts,
//! so that one build runs everywhere and uses them only where they are installed. KataGo links
//! them when it is built, one backend a build; this engine loads them, and starts on another
//! backend where they are missing (DIFFERENCES.md).
//!
//! The libraries are looked for in the folder given to [`look_in`], then in the executable's,
//! then where the system looks for libraries (`PATH` on Windows, `LD_LIBRARY_PATH` and the
//! system's folders on Linux). TensorRT and cudarc load them by name, and the libraries load
//! their own parts by name when they need them (TensorRT's builder resources, several GB, only
//! when it builds an engine). On Windows the given folder is added to where libraries are
//! looked for, so that each is loaded only when needed. Linux has no such call once a process
//! runs, so there the main libraries in the folders are loaded first by their full paths, after
//! which loading them by name finds them.

use std::path::Path;

/// Where NVIDIA's runtime libraries are looked for first: `dir` (the caller's folder) if given,
/// then the executable's folder. Folders that do not exist and libraries that do not load are
/// passed over: what is missing shows when a backend starts.
pub fn look_in(dir: Option<&Path>) {
    #[cfg(windows)]
    if let Some(dir) = dir {
        windows::set_dll_directory(dir);
    }
    // Windows looks in the executable's folder by itself.
    #[cfg(not(windows))]
    {
        let mut dirs: Vec<std::path::PathBuf> = dir.map(Path::to_path_buf).into_iter().collect();
        if let Some(exe_dir) = std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(Path::to_path_buf))
        {
            dirs.push(exe_dir);
        }
        unix::preload(&dirs);
    }
}

#[cfg(windows)]
mod windows {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        /// Adds a folder to where `LoadLibrary` looks, after the executable's (Win32
        /// `SetDllDirectoryW`).
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }

    /// Adds `dir` to where the process looks for libraries.
    pub(super) fn set_dll_directory(dir: &Path) {
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: `wide` is a terminated UTF-16 path, alive during the call. A failure (no such
        // folder) leaves the search as it was, which the backends then report.
        let _ = unsafe { SetDllDirectoryW(wide.as_ptr()) };
    }
}

#[cfg(not(windows))]
mod unix {
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, PoisonError};

    /// The start of the file names of the libraries the engine loads by name, and of those they
    /// load by name in turn (cuBLAS Lt, cuDNN's parts, NVRTC's builtins).
    const LIBRARY_PREFIXES: &[&str] = &[
        "libnvinfer.",
        "libnvonnxparser.",
        "libcublas",
        "libcudnn",
        "libnvrtc",
    ];

    /// The libraries loaded from the folders, kept loaded for the life of the process.
    static LOADED: Mutex<Vec<(PathBuf, libloading::Library)>> = Mutex::new(Vec::new());

    /// Whether `name` is a shared library of [`LIBRARY_PREFIXES`]. TensorRT's builder
    /// resources (`libnvinfer_builder_resource*`, several GB, loaded by TensorRT when it builds
    /// an engine) and its other parts are not among them.
    pub(super) fn is_runtime_library(name: &str) -> bool {
        name.contains(".so") && LIBRARY_PREFIXES.iter().any(|p| name.starts_with(p))
    }

    /// Loads the libraries of [`is_runtime_library`] found in `dirs`, with `RTLD_GLOBAL`, so
    /// that later loads by name find them. A library that needs another is tried again once
    /// the others are loaded.
    pub(super) fn preload(dirs: &[PathBuf]) {
        let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
        let mut pending: Vec<PathBuf> = Vec::new();
        for dir in dirs {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            let mut files: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(is_runtime_library)
                })
                .filter_map(|p| p.canonicalize().ok())
                .collect();
            files.sort();
            files.dedup();
            for f in files {
                if !loaded.iter().any(|(l, _)| *l == f) && !pending.contains(&f) {
                    pending.push(f);
                }
            }
        }
        // Each pass loads what it can; one that loads nothing ends it.
        loop {
            let before = pending.len();
            pending.retain(|path| match open(path) {
                Ok(lib) => {
                    loaded.push((path.clone(), lib));
                    false
                }
                Err(_) => true,
            });
            if pending.is_empty() || pending.len() == before {
                break;
            }
        }
    }

    fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
        use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
        // SAFETY: NVIDIA's runtime libraries run no code at load that depends on the caller.
        unsafe { Library::open(Some(path), RTLD_NOW | RTLD_GLOBAL) }.map(Into::into)
    }
}

/// TensorRT's C entry points, which the shim calls (`krs_trt_set_entry` in `trt/shim.cpp`).
#[cfg(feature = "tensorrt")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TrtEntry {
    lib_version: unsafe extern "C" fn() -> i32,
    create_builder: unsafe extern "C" fn(*mut std::ffi::c_void, i32) -> *mut std::ffi::c_void,
    create_runtime: unsafe extern "C" fn(*mut std::ffi::c_void, i32) -> *mut std::ffi::c_void,
    create_parser: unsafe extern "C" fn(
        *mut std::ffi::c_void,
        *mut std::ffi::c_void,
        std::ffi::c_int,
    ) -> *mut std::ffi::c_void,
}

/// The names of TensorRT 10's libraries, the version the shim is built for.
#[cfg(all(feature = "tensorrt", windows))]
const TRT_LIBRARIES: (&str, &str) = ("nvinfer_10.dll", "nvonnxparser_10.dll");
#[cfg(all(feature = "tensorrt", not(windows)))]
const TRT_LIBRARIES: (&str, &str) = ("libnvinfer.so.10", "libnvonnxparser.so.10");

/// TensorRT's entry points, loaded once: TensorRT's libraries stay loaded from then on.
///
/// # Errors
///
/// TensorRT 10's libraries are not found, or lack an entry point.
#[cfg(feature = "tensorrt")]
pub(crate) fn trt_entry() -> Result<TrtEntry, String> {
    static ENTRY: std::sync::OnceLock<Result<TrtEntry, String>> = std::sync::OnceLock::new();
    ENTRY
        .get_or_init(|| {
            let load = |name: &str| {
                // SAFETY: as in `open`.
                unsafe { libloading::Library::new(name) }
                    .map_err(|e| format!("TensorRT's library {name} could not be loaded ({e})"))
            };
            let infer = load(TRT_LIBRARIES.0)?;
            let parser = load(TRT_LIBRARIES.1)?;
            let missing = |e: libloading::Error| format!("TensorRT lacks an entry point ({e})");
            // SAFETY: the types are those of TensorRT 10's declarations, named in the shim.
            let entry = unsafe {
                TrtEntry {
                    lib_version: *infer.get(b"getInferLibVersion\0").map_err(missing)?,
                    create_builder: *infer
                        .get(b"createInferBuilder_INTERNAL\0")
                        .map_err(missing)?,
                    create_runtime: *infer
                        .get(b"createInferRuntime_INTERNAL\0")
                        .map_err(missing)?,
                    create_parser: *parser
                        .get(b"createNvOnnxParser_INTERNAL\0")
                        .map_err(missing)?,
                }
            };
            // Kept loaded for the life of the process, as the entry points point into them.
            std::mem::forget(infer);
            std::mem::forget(parser);
            Ok(entry)
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(windows))]
    #[test]
    fn runtime_libraries_by_name() {
        use unix::is_runtime_library;
        assert!(is_runtime_library("libnvinfer.so.10"));
        assert!(is_runtime_library("libnvonnxparser.so.10.16.0"));
        assert!(is_runtime_library("libcublasLt.so.12"));
        assert!(is_runtime_library("libcudnn_graph.so.9"));
        assert!(!is_runtime_library(
            "libnvinfer_builder_resource_sm89.so.10.16.0"
        ));
        assert!(!is_runtime_library("libnvinfer_lean.so.10"));
        assert!(!is_runtime_library("libnvinfer_static.a"));
        assert!(!is_runtime_library("libcuda.so.1"));
    }

    #[test]
    fn missing_folders_are_passed_over() {
        look_in(Some(Path::new("/no/such/folder/for/kosumi-engine")));
    }
}
