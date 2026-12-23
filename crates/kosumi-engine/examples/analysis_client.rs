//! Times an analysis engine run as a separate program, this engine or KataGo, so that both are
//! measured in the same way: it starts the program, sends it the requests of a file one after
//! another, each once the one before is answered, and times each from its sending to its final
//! answer. Both engines then search under the same config and the same requests, which
//! KataGo's `benchmark` does not do: it reads the config as GTP's.
//!
//! Usage: `cargo run --release --example analysis_client -- REQUESTS.jsonl MAX_VISITS PROGRAM [ARGS...]`
//! where `PROGRAM ARGS...` starts the engine, such as `katago analysis -model M -config C`.
//! The first requests ([`WARM_UPS`]) are answered and not counted. The last line printed is
//! `result: ` and the totals of the others as JSON.

use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};
use std::time::Instant;

use serde_json::{Value, json};

/// The requests sent first and left out of the totals: during them the engine still builds what
/// it makes at first use, such as the recorded CUDA graph of each batch size. Fewer would count
/// that time; more would only leave fewer positions to measure.
const WARM_UPS: usize = 2;

/// The arguments before the program's own: the requests, the visits and the program.
const OWN_ARGS: usize = 3;

/// The engine's process, with its answers read line by line.
struct Client {
    child: Child,
    requests: ChildStdin,
    answers: BufReader<ChildStdout>,
}

impl Client {
    /// Starts the engine. Its messages go to this program's stderr.
    fn start(program: &str, args: &[String]) -> Result<Self, Box<dyn Error>> {
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("{program}: {e}"))?;
        let requests = child.stdin.take().ok_or("no stdin")?;
        let answers = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        Ok(Self {
            child,
            requests,
            answers,
        })
    }

    /// Sends `request` and waits for its final answer: the seconds and the root's visits.
    fn time(&mut self, request: &Value) -> Result<(f64, i64), Box<dyn Error>> {
        let start = Instant::now();
        writeln!(self.requests, "{request}")?;
        self.requests.flush()?;
        loop {
            let mut line = String::new();
            if self.answers.read_line(&mut line)? == 0 {
                return Err("the engine ended before it answered".into());
            }
            let seconds = start.elapsed().as_secs_f64();
            let answer: Value = serde_json::from_str(&line)?;
            if answer.get("error").is_some() || answer.get("warning").is_some() {
                return Err(line.into());
            }
            if answer["id"] == request["id"] && answer["isDuringSearch"] != true {
                let visits = answer["rootInfo"]["visits"].as_i64().ok_or("no visits")?;
                return Ok((seconds, visits));
            }
        }
    }

    /// Closes the engine's stdin, which ends it, and waits for it.
    fn finish(self) -> Result<(), Box<dyn Error>> {
        let Self {
            mut child,
            requests,
            answers,
        } = self;
        drop(requests);
        let status = child.wait()?;
        drop(answers);
        if status.success() {
            Ok(())
        } else {
            Err(format!("the engine ended with {status}").into())
        }
    }
}

/// The requests of `file`, each with `max_visits`.
fn read_requests(file: &str, max_visits: u32) -> Result<Vec<Value>, Box<dyn Error>> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let mut requests = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let mut request: Value = serde_json::from_str(line)?;
        request["maxVisits"] = json!(max_visits);
        requests.push(request);
    }
    if requests.len() <= WARM_UPS {
        return Err(format!("{file}: needs more than {WARM_UPS} requests").into());
    }
    Ok(requests)
}

fn run(args: &[String]) -> Result<(), Box<dyn Error>> {
    if args.len() < OWN_ARGS {
        return Err("usage: analysis_client REQUESTS.jsonl MAX_VISITS PROGRAM [ARGS...]".into());
    }
    let requests = read_requests(&args[0], args[1].parse()?)?;
    let mut client = Client::start(&args[2], &args[OWN_ARGS..])?;
    let (mut seconds, mut visits) = (0.0, 0);
    for (i, request) in requests.iter().enumerate() {
        let (took, searched) = client.time(request)?;
        let warm_up = i < WARM_UPS;
        // The first includes the start of the engine.
        println!(
            "{} {searched} visits in {took:.3} s{}",
            request["id"],
            if warm_up { " (not counted)" } else { "" }
        );
        if !warm_up {
            seconds += took;
            visits += searched;
        }
    }
    client.finish()?;
    #[expect(clippy::cast_precision_loss, reason = "a count of visits")]
    let rate = visits as f64 / seconds;
    println!(
        "result: {}",
        json!({"visitsPerSecond": rate, "visits": visits, "seconds": seconds,
               "requests": requests.len() - WARM_UPS})
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e}");
            ExitCode::FAILURE
        }
    }
}
