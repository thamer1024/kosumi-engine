//! The library runs inside an app: it never writes to standard output or standard error, and
//! never ends the process. Its messages go to `StartInfo::messages` and `take_messages`
//! instead (DIFFERENCES.md). This reads the library's sources, all but the program's
//! `main.rs` and the tests, and fails on any call that would.

use std::path::{Path, PathBuf};

/// Calls the library's Rust code must not make.
const RUST_FORBIDDEN: &[&str] = &[
    "println!",
    "eprintln!",
    "print!(",
    "eprint!(",
    "dbg!(",
    "io::stdout(",
    "io::stderr(",
    "process::exit",
    "process::abort",
];

/// Calls the TensorRT shim must not make.
const CPP_FORBIDDEN: &[&str] = &[
    "std::cout",
    "std::cerr",
    "std::clog",
    " printf(",
    "fprintf(",
    "puts(",
    "abort(",
    "exit(",
    "std::terminate",
    "assert(",
];

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// Whether the whole file is a test module (`#[cfg(test)] mod name;` in its parent).
fn test_only(path: &Path) -> bool {
    let name = path.file_name().unwrap().to_str().unwrap();
    name.ends_with("tests.rs") || name == "emu.rs" || path.ends_with("nn/metal/mps/cpu.rs")
}

/// The file without its inline test module, which by this crate's layout comes last.
fn without_tests(text: &str) -> &str {
    text.find("\n#[cfg(test)]\nmod tests {")
        .map_or(text, |i| &text[..i])
}

/// Whether `line` calls `name`: not as the end of a longer name (`getNbOutputs(` is not
/// `puts(`).
fn calls(line: &str, name: &str) -> bool {
    line.match_indices(name).any(|(i, _)| {
        let starts_name = name.starts_with(|c: char| c.is_alphanumeric() || c == '_');
        !starts_name
            || line[..i]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'))
    })
}

/// Lines that are not comments, with their numbers.
fn code_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l))
        .filter(|(_, l)| {
            let t = l.trim_start();
            !(t.starts_with("//") || t.starts_with("/*") || t.starts_with('*'))
        })
}

#[test]
fn the_library_neither_writes_to_the_console_nor_ends_the_process() {
    let mut all = Vec::new();
    files(&src_dir(), &mut all);
    let mut found = Vec::new();
    for path in &all {
        let ext = path.extension().and_then(|e| e.to_str());
        let forbidden = match ext {
            Some("rs") if !path.ends_with("src/main.rs") && !test_only(path) => RUST_FORBIDDEN,
            Some("cpp" | "h") if path.starts_with(src_dir().join("nn/trt")) => CPP_FORBIDDEN,
            _ => continue,
        };
        let text = std::fs::read_to_string(path).unwrap();
        for (n, line) in code_lines(without_tests(&text)) {
            for f in forbidden {
                if calls(line, f) {
                    found.push(format!("{}:{n}: {}", path.display(), line.trim()));
                }
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

#[test]
fn the_scan_finds_what_it_looks_for() {
    let text = "fn f() {\n    // eprintln!(\"comment\");\n    eprintln!(\"x\");\n}\n#[cfg(test)]\nmod tests {\n    eprintln!(\"y\");\n}\n";
    let hits: Vec<usize> = code_lines(without_tests(text))
        .filter(|(_, l)| RUST_FORBIDDEN.iter().any(|f| calls(l, f)))
        .map(|(n, _)| n)
        .collect();
    assert_eq!(hits, [3]);
    assert!(!calls("n = layer->getNbOutputs();", "puts("));
    assert!(calls("  puts(\"x\");", "puts("));
    assert!(calls("std::process::exit(1)", "process::exit"));
}
