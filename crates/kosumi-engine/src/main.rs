//! `kosumi-engine analysis`: the same stdin/stdout JSON protocol and the same arguments as
//! `katago analysis` (KataGo 1.19.0 `cpp/command/analysis.cpp`).

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use kosumi_engine::{BackendKind, Engine, EngineArgs};

const USAGE: &str = "Usage: kosumi-engine analysis -model FILE [-human-model FILE] -config FILE \
                     [-config FILE ...] [-override-config KEYVALUEPAIRS ...]\n       \
                     kosumi-engine net-header -model FILE -output DIR";
/// Not in KataGo: writes a model's header into a folder (`nn::net_header`).
const NET_HEADER_COMMAND: &str = "net-header";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|c| c == NET_HEADER_COMMAND) {
        return write_net_header(&args[1..]);
    }
    let engine_args = match parse_args(&args) {
        Ok(a) => a,
        Err(message) => {
            eprintln!("Error: {message}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    let on_response = |line: String| {
        // The library writes nothing itself; its messages go where KataGo writes them.
        print_messages(kosumi_engine::take_messages());
        let mut out = std::io::stdout().lock();
        // KataGo writes each line with `endl`, which flushes. A closed stdout ends output.
        let _ = writeln!(out, "{line}").and_then(|()| out.flush());
    };
    let (engine, info) = match Engine::start(&engine_args, on_response) {
        Ok(started) => started,
        Err(e) => {
            eprintln!("Error: {e}");
            return ExitCode::FAILURE;
        }
    };
    print_messages(info.messages);
    for warning in &info.warnings {
        eprintln!("{warning}");
    }
    // Not in KataGo: whether settings measured for this machine are in use (`tuning`).
    let tuning_file = info
        .tuning
        .file
        .as_ref()
        .map_or(String::new(), |f| format!(" ({})", f.display()));
    eprintln!("Tuning: {}{tuning_file}", info.tuning.state.label());
    eprintln!(
        "{} {} ({}, KataGo {} compatible, {}): Started, ready to begin handling requests",
        info.engine_name, info.engine_version, info.git_rev, info.katago_version, info.backend
    );

    // KataGo reads lines with `getline`, splitting on '\n' only.
    let mut stdin = std::io::stdin().lock();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match stdin.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(_) => engine.send(&String::from_utf8_lossy(&buf)),
            Err(e) => {
                eprintln!("Error: reading stdin: {e}");
                break;
            }
        }
    }
    engine.finish();
    print_messages(kosumi_engine::take_messages());
    ExitCode::SUCCESS
}

/// `net-header -model FILE -output DIR`: writes the model's header into the folder and prints
/// the file written.
fn write_net_header(args: &[String]) -> ExitCode {
    let parsed = parse_net_header_args(args).and_then(|(model, dir)| {
        kosumi_engine::nn::net_header::write_net_header(&model, &dir).map_err(|e| e.to_string())
    });
    match parsed {
        Ok(path) => {
            println!("{}", path.display());
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("Error: {message}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}

/// The model file and the folder of `net-header`'s options.
fn parse_net_header_args(args: &[String]) -> Result<(PathBuf, PathBuf), String> {
    let (mut model, mut output) = (None, None);
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let name = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-'));
        let value = iter.next().ok_or(format!("missing value for {arg}"));
        match name {
            Some("model") => model = Some(PathBuf::from(value?)),
            Some("output") => output = Some(PathBuf::from(value?)),
            _ => return Err(format!("unknown argument {arg}")),
        }
    }
    Ok((
        model.ok_or("-model FILE is required")?,
        output.ok_or("-output DIR is required")?,
    ))
}

/// Writes the library's messages to stderr, where KataGo writes them.
fn print_messages(lines: Vec<String>) {
    for line in lines {
        eprintln!("{line}");
    }
}

/// Parses `analysis` and its options. Options may start with `-` or `--`, as in TCLAP.
fn parse_args(args: &[String]) -> Result<EngineArgs, String> {
    let (command, rest) = args.split_first().ok_or("no command given")?;
    if command != "analysis" {
        return Err(format!(
            "unknown command {command}, only analysis is supported"
        ));
    }
    let mut engine_args = EngineArgs {
        // KataGo runs the backend it was built for; this takes the first of those built in
        // that starts, NVIDIA's where their runtime is installed (DIFFERENCES.md).
        backend: BackendKind::Auto,
        ..EngineArgs::default()
    };
    let mut model = None;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        let name = arg.strip_prefix("--").or_else(|| arg.strip_prefix('-'));
        let Some(name) = name else {
            return Err(format!("unexpected argument {arg}"));
        };
        let mut value = || {
            iter.next()
                .cloned()
                .ok_or(format!("missing value for {arg}"))
        };
        match name {
            "model" => model = Some(PathBuf::from(value()?)),
            "human-model" => engine_args.human_model = Some(PathBuf::from(value()?)),
            "config" => engine_args.configs.push(PathBuf::from(value()?)),
            "override-config" => engine_args.override_configs.push(value()?),
            // This engine's own: the backend to run on, `auto` by default.
            "backend" => {
                let name = value()?;
                engine_args.backend = BackendKind::from_label(&name)
                    .ok_or(format!("backend {name} is not built in"))?;
            }
            _ => return Err(format!("unknown argument {arg}")),
        }
    }
    engine_args.model = model.ok_or("-model FILE is required")?;
    Ok(engine_args)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn net_header_takes_a_model_and_a_folder() {
        let parsed = parse_net_header_args(&strings(&["-model", "m.bin.gz", "--output", "out"]));
        assert_eq!(
            parsed,
            Ok((PathBuf::from("m.bin.gz"), PathBuf::from("out")))
        );
        let error = |args: &[&str]| parse_net_header_args(&strings(args)).unwrap_err();
        assert_eq!(error(&["-model", "m"]), "-output DIR is required");
        assert_eq!(error(&["-output", "o"]), "-model FILE is required");
        assert_eq!(error(&["-model"]), "missing value for -model");
        assert_eq!(error(&["-bogus", "x"]), "unknown argument -bogus");
    }

    #[test]
    fn parses_katago_style_arguments() {
        let args = strings(&[
            "analysis",
            "-model",
            "m.bin.gz",
            "--config",
            "a.cfg",
            "-config",
            "b.cfg",
            "-override-config",
            "maxVisits=5",
        ]);
        let parsed = parse_args(&args).unwrap();
        assert_eq!(parsed.model, PathBuf::from("m.bin.gz"));
        assert_eq!(parsed.human_model, None);
        assert_eq!(
            parsed.configs,
            [PathBuf::from("a.cfg"), PathBuf::from("b.cfg")]
        );
        assert_eq!(parsed.override_configs, ["maxVisits=5"]);
        assert_eq!(parsed.backend, BackendKind::Auto);
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(parse_args(&strings(&["gtp"])).is_err());
        assert!(parse_args(&strings(&["analysis", "-config", "a.cfg"])).is_err());
        assert!(parse_args(&strings(&["analysis", "-model"])).is_err());
        assert!(parse_args(&strings(&["analysis", "-bogus", "x"])).is_err());
    }
}
