//! Metal Fused's `auto` mode (`mf_engine.mm` `AutoSelect`, the `metal-fused` branch):
//! where both run, the first evaluations alternate between Metal Fused and KataGo's own
//! MPSGraph net, and Metal Fused is kept only if it is at least 10% faster per position. The
//! decision is saved under `~/.katago/metalfused/autoselect.txt`, keyed by the GPU, the OS,
//! this port's version of Metal Fused, the model and the net's size, and read at the next
//! start, which then builds only the net chosen. `MF_RETUNE=1` measures again.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use crate::nn::backend::{Backend, BackendError, BatchPolicy, NetInput, NetOutput};

/// The version of Metal Fused in this port, part of the key: raise it when the kernels or
/// the plan change much, so the decisions saved before are measured again.
pub(crate) const MF_VERSION: &str = "kosumi-engine-mf-1";
/// Calls of each net not timed at the start. `kAutoWarmupCalls`.
const WARMUP_CALLS: usize = 8;
/// Times per position of each net to compare. `kAutoSamples`.
const SAMPLES: usize = 40;
/// Metal Fused is kept when its median is below this share of the other's. `kAutoMargin`.
const MARGIN: f64 = 0.9;

/// Which net runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Choice {
    /// Metal Fused.
    Fused,
    /// KataGo's MPSGraph net.
    Stock,
}

/// A saved decision and the medians behind it, in milliseconds per position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Decision {
    pub choice: Choice,
    pub fused_ms: f64,
    pub stock_ms: f64,
}

/// `~/.katago/metalfused/autoselect.txt`, as Metal Fused `autoCachePath`.
pub(crate) fn default_path() -> PathBuf {
    std::env::var_os("HOME")
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
        .join(".katago/metalfused/autoselect.txt")
}

/// The decision saved for `key` in `path`, unless `MF_RETUNE=1`. `autoLoad`.
pub(crate) fn load(path: &Path, key: &str) -> Option<Decision> {
    if std::env::var("MF_RETUNE").is_ok_and(|v| v == "1") {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().find_map(|line| {
        let mut f = line.split('\t');
        if f.next()? != key {
            return None;
        }
        let choice = if f.next()? == "fused" {
            Choice::Fused
        } else {
            Choice::Stock
        };
        Some(Decision {
            choice,
            fused_ms: f.next()?.parse().ok()?,
            stock_ms: f.next()?.parse().ok()?,
        })
    })
}

/// Saves `d` for `key` in `path`, in place of the line of the same key. `autoSave`.
///
/// # Errors
///
/// The file could not be written.
pub(crate) fn save(path: &Path, key: &str, d: Decision) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let prefix = format!("{key}\t");
    let mut lines: Vec<String> = std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with(&prefix))
        .map(str::to_owned)
        .collect();
    let when = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |t| t.as_secs());
    lines.push(format!(
        "{key}\t{}\t{}\t{}\t{when}",
        if d.choice == Choice::Fused {
            "fused"
        } else {
            "ref"
        },
        d.fused_ms,
        d.stock_ms
    ));
    std::fs::write(path, lines.join("\n") + "\n")
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// Picks the net from the samples, once both have enough.
fn decide(fused: &[f64], stock: &[f64]) -> Option<Decision> {
    if fused.len() < SAMPLES || stock.len() < SAMPLES {
        return None;
    }
    let (f, s) = (median(fused.to_vec()), median(stock.to_vec()));
    Some(Decision {
        choice: if f < s * MARGIN {
            Choice::Fused
        } else {
            Choice::Stock
        },
        fused_ms: f * 1000.0,
        stock_ms: s * 1000.0,
    })
}

/// The measuring, then the decision.
struct State {
    calls: [usize; 2],
    samples: [Vec<f64>; 2],
    turn: usize,
    decision: Option<Decision>,
}

/// Both nets, until the faster is known; then only it.
pub(crate) struct AutoSelect {
    nets: Mutex<[Option<Arc<dyn Backend>>; 2]>,
    state: Mutex<State>,
    store: Option<(PathBuf, String)>,
}

impl AutoSelect {
    /// Measures `fused` against `stock`, and saves the decision under `key` in `path` if
    /// `store` is given.
    pub(crate) fn new(
        fused: Arc<dyn Backend>,
        stock: Arc<dyn Backend>,
        store: Option<(PathBuf, String)>,
    ) -> Self {
        Self {
            nets: Mutex::new([Some(fused), Some(stock)]),
            state: Mutex::new(State {
                calls: [0; 2],
                samples: [Vec::new(), Vec::new()],
                turn: 0,
                decision: None,
            }),
            store,
        }
    }

    /// The decision, once made.
    pub(crate) fn decision(&self) -> Option<Decision> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .decision
    }

    fn net(&self, i: usize) -> Option<Arc<dyn Backend>> {
        self.nets.lock().unwrap_or_else(PoisonError::into_inner)[i].clone()
    }

    /// Records a call of net `i` that took `secs` for `batch` positions, and decides when
    /// both have enough samples: the other net is then dropped.
    fn record(&self, i: usize, secs: f64, batch: usize) {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.decision.is_some() {
            return;
        }
        st.calls[i] += 1;
        if st.calls[i] > WARMUP_CALLS {
            #[expect(clippy::cast_precision_loss, reason = "a batch's size")]
            st.samples[i].push(secs / batch.max(1) as f64);
        }
        let Some(d) = decide(&st.samples[0], &st.samples[1]) else {
            return;
        };
        st.decision = Some(d);
        drop(st);
        let loser = usize::from(d.choice == Choice::Fused);
        self.nets.lock().unwrap_or_else(PoisonError::into_inner)[loser] = None;
        if let Some((path, key)) = &self.store {
            // The decision stands for this run even if it cannot be saved.
            let _ = save(path, key, d);
        }
    }
}

impl Backend for AutoSelect {
    fn name(&self) -> &'static str {
        "Metal"
    }

    fn device(&self) -> String {
        let nets = self.nets.lock().unwrap_or_else(PoisonError::into_inner);
        match (self.decision(), &nets[0], &nets[1]) {
            (Some(d), _, _) => {
                let i = usize::from(d.choice == Choice::Stock);
                let dev = nets[i].as_ref().map(|n| n.device()).unwrap_or_default();
                format!(
                    "{dev} (chosen by measuring: Metal Fused {:.2} ms, MPSGraph {:.2} ms per position)",
                    d.fused_ms, d.stock_ms
                )
            }
            (None, Some(f), Some(s)) => format!(
                "{} or {}, whichever the first evaluations find faster",
                f.device(),
                s.device()
            ),
            _ => String::new(),
        }
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::Dynamic
    }

    fn prepare(&self, max_batch_size: usize) -> Result<(), BackendError> {
        for net in [self.net(0), self.net(1)].into_iter().flatten() {
            net.prepare(max_batch_size)?;
        }
        Ok(())
    }

    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let i = {
            let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            match st.decision {
                Some(d) => usize::from(d.choice == Choice::Stock),
                None => {
                    st.turn ^= 1;
                    st.turn
                }
            }
        };
        let (i, net) = match self.net(i) {
            Some(net) => (i, net),
            // Decided by another thread meanwhile: the other is the one kept.
            None => (
                1 - i,
                self.net(1 - i)
                    .ok_or_else(|| BackendError("no Metal net".into()))?,
            ),
        };
        let start = Instant::now();
        let out = net.apply(input)?;
        self.record(i, start.elapsed().as_secs_f64(), input.batch);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A net that takes `delay` per call and gives `tag` as its value.
    struct Slow {
        delay: Duration,
        tag: f32,
    }

    impl Backend for Slow {
        fn name(&self) -> &'static str {
            "slow"
        }
        fn device(&self) -> String {
            format!("slow {}", self.tag)
        }
        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }
        fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
            std::thread::sleep(self.delay);
            Ok(NetOutput {
                policy: vec![],
                policy_pass: vec![],
                value: vec![self.tag; input.batch * 3],
                score_value: vec![],
                ownership: vec![],
            })
        }
    }

    fn run(auto: &AutoSelect, n: usize) -> Vec<f32> {
        let input = NetInput {
            batch: 1,
            x_len: 1,
            y_len: 1,
            spatial: &[],
            global: &[],
            meta: None,
        };
        (0..n)
            .map(|_| auto.apply(&input).unwrap().value[0])
            .collect()
    }

    #[test]
    fn the_faster_is_kept_and_saved() {
        let dir = std::env::temp_dir().join(format!("krs-autoselect-{}", std::process::id()));
        let path = dir.join("autoselect.txt");
        let fused = Arc::new(Slow {
            delay: Duration::from_micros(200),
            tag: 1.0,
        });
        let stock = Arc::new(Slow {
            delay: Duration::from_millis(2),
            tag: 2.0,
        });
        let auto = AutoSelect::new(fused, stock, Some((path.clone(), "k1".into())));
        let calls = 2 * (WARMUP_CALLS + SAMPLES);
        let values = run(&auto, calls);
        assert!(values.contains(&2.0), "both ran while measuring");
        let d = auto.decision().unwrap();
        assert_eq!(d.choice, Choice::Fused);
        assert!(run(&auto, 5).iter().all(|&v| v == 1.0));
        assert!(auto.net(1).is_none(), "the slower net is dropped");
        assert!(auto.device().starts_with("slow 1 (chosen by measuring"));
        assert_eq!(load(&path, "k1").map(|d| d.choice), Some(Choice::Fused));
        assert_eq!(load(&path, "k2"), None);
        // A second key keeps the first's line.
        save(
            &path,
            "k2",
            Decision {
                choice: Choice::Stock,
                fused_ms: 2.0,
                stock_ms: 1.0,
            },
        )
        .unwrap();
        assert_eq!(load(&path, "k1").map(|d| d.choice), Some(Choice::Fused));
        assert_eq!(load(&path, "k2").map(|d| d.choice), Some(Choice::Stock));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn metal_fused_must_be_a_tenth_faster() {
        let s = vec![1.0; SAMPLES];
        assert_eq!(decide(&s, &s).unwrap().choice, Choice::Stock);
        let f = vec![0.85; SAMPLES];
        assert_eq!(decide(&f, &s).unwrap().choice, Choice::Fused);
        assert_eq!(decide(&f[1..], &s), None);
    }
}
