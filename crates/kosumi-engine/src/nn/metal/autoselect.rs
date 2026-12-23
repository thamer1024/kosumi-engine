//! Metal Fused's `auto` mode (`mf_engine.mm` `AutoSelect`, the `metal-fused` branch), here
//! only with `MF_ENGINE=measure`: by default the net is picked by the GPU and the net
//! (`metal::default_choice`, decided 2026-12-20). Where both run, Metal Fused and
//! then KataGo's own MPSGraph net each evaluate made-up positions for a period of their own
//! while the engine starts, and Metal Fused is kept only if it is at least 10% faster per
//! position. The branch alternates the nets call by call during the first real evaluations
//! instead; this port does not, because the GPU's clock follows the load it gets: on an M5,
//! MPSGraph's batches of 2 left the GPU at its lowest clock after about a second, where Metal
//! Fused's kept it near the highest, and alternating kept the clock high for MPSGraph too,
//! making it look about 3 times faster than it then ran; and measuring during real evaluations
//! left a fast net such as b10c128 undecided after a short session. Whether MPSGraph's clock
//! falls differs from run to run, so a measuring may still miss it. The
//! decision is saved under `~/.katago/metalfused/autoselect.txt`, keyed by the GPU, the OS,
//! this port's version of Metal Fused, the model and the net's size, and read at the next
//! start, which then builds only the net chosen. `MF_RETUNE=1` measures again.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use crate::nn::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader, NetInput,
    NetOutput,
};

/// The version of Metal Fused in this port, part of the key: raise it when the kernels or
/// the plan change much, or KataGo's net does, or the measuring does, so the decisions saved
/// before are measured again (2: KataGo's trunk in fp16; 3: each net measured in a period of
/// its own; 5: measured at the start, Metal Fused kept only if 10% faster).
pub(crate) const MF_VERSION: &str = "kosumi-engine-mf-5";
/// Seconds each net spends evaluating before its times count, for the GPU's clock to settle at
/// the load the net gives it: on an M5 the clock had fallen to its lowest about 1 s into
/// MPSGraph's batches of 2. Longer delays the decision; shorter may time a clock still falling.
const SETTLE_SECS: f64 = 2.0;
/// Seconds each net spends evaluating while it is timed, after it settles. Longer delays the
/// decision; shorter gives fewer samples.
const MEASURE_SECS: f64 = 2.0;
/// The fewest times per position of each net to compare, whatever the time spent: as Metal
/// Fused's 40 samples (`kAutoSamples`), halved since the periods are timed in seconds as well.
const MIN_SAMPLES: usize = 20;
/// Metal Fused is kept when its median is below this share of the other's. `kAutoMargin`.
const MARGIN: f64 = 0.9;
/// The most seconds the measuring at the start may take, in case a net is far slower than the
/// periods assume; the nets are then compared on what was timed. About four times what the
/// periods take; shorter may cut a slow GPU's measuring short.
const MAX_MEASURE_SECS: f64 = 30.0;
/// Positions in each evaluation while measuring: what KataGo's fixed shape gives the app's 4
/// search threads (`batch_setup::fixed_shape_max_batch_size`), the light load at which
/// MPSGraph left the GPU's clock at its lowest.
const MEASURE_BATCH: usize = 2;

/// How long each net runs while the nets are measured.
#[derive(Debug, Clone, Copy)]
struct Periods {
    /// Seconds of evaluation not timed.
    settle: f64,
    /// Seconds of evaluation timed after them.
    measure: f64,
    /// The fewest samples.
    min_samples: usize,
}

/// The periods of a real run.
const PERIODS: Periods = Periods {
    settle: SETTLE_SECS,
    measure: MEASURE_SECS,
    min_samples: MIN_SAMPLES,
};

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

/// Made-up positions to measure the nets on: [`MEASURE_BATCH`] empty boards filling the net,
/// with zero metadata for a net that takes it.
pub(crate) struct MeasureInput {
    nn_x: usize,
    nn_y: usize,
    spatial: Vec<f32>,
    global: Vec<f32>,
    meta: Option<Vec<f32>>,
}

impl MeasureInput {
    /// The positions for `desc`'s net at `nn_x × nn_y`.
    pub(crate) fn new(desc: &crate::nn::desc::ModelDesc, nn_x: usize, nn_y: usize) -> Self {
        let n = |c: i32| usize::try_from(c).unwrap_or(0);
        Self::blank(
            (nn_x, nn_y),
            n(desc.num_input_channels),
            n(desc.num_input_global_channels),
            n(desc.num_input_meta_channels),
        )
    }

    /// Empty boards of `channels` spatial, `global` and `meta` channels: channel 0, on the
    /// board, is 1 and the rest 0.
    fn blank((nn_x, nn_y): (usize, usize), channels: usize, global: usize, meta: usize) -> Self {
        let points = MEASURE_BATCH * nn_x * nn_y;
        let mut spatial = vec![0.0; points * channels];
        if channels > 0 {
            spatial.iter_mut().step_by(channels).for_each(|v| *v = 1.0);
        }
        Self {
            nn_x,
            nn_y,
            spatial,
            global: vec![0.0; MEASURE_BATCH * global],
            meta: (meta > 0).then(|| vec![0.0; MEASURE_BATCH * meta]),
        }
    }

    /// The positions as a batch.
    pub(crate) fn input(&self) -> NetInput<'_> {
        NetInput {
            batch: MEASURE_BATCH,
            x_len: self.nn_x,
            y_len: self.nn_y,
            spatial: &self.spatial,
            global: &self.global,
            meta: self.meta.as_deref(),
        }
    }
}

/// Picks the net from the samples, once both have at least `min_samples`.
fn decide(fused: &[f64], stock: &[f64], min_samples: usize) -> Option<Decision> {
    if fused.len() < min_samples || stock.len() < min_samples {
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
    /// The net running while they are measured: Metal Fused (0), then KataGo's (1).
    current: usize,
    /// Seconds the current net has spent evaluating.
    busy: f64,
    /// Seconds per position of each net, timed after it settled.
    samples: [Vec<f64>; 2],
    decision: Option<Decision>,
}

/// Both nets, until the faster is known; then only it.
pub(crate) struct AutoSelect {
    nets: Mutex<[Option<Arc<dyn ComputeContext>>; 2]>,
    header: ModelHeader,
    /// KataGo's net's batch policy: a fixed shape when it pads its batches (KataGo 1.19.0
    /// `metalPadBatch`), which Metal Fused runs too, as KataGo's Metal backend has one policy.
    policy: BatchPolicy,
    periods: Periods,
    state: Mutex<State>,
    store: Option<(PathBuf, String)>,
}

impl AutoSelect {
    /// Measures `fused` against `stock`, and saves the decision under `key` in `path` if
    /// `store` is given.
    pub(crate) fn new(
        fused: Arc<dyn ComputeContext>,
        stock: Arc<dyn ComputeContext>,
        store: Option<(PathBuf, String)>,
    ) -> Self {
        Self::with_periods(fused, stock, store, PERIODS)
    }

    /// As [`Self::new`], each net running for `periods`.
    fn with_periods(
        fused: Arc<dyn ComputeContext>,
        stock: Arc<dyn ComputeContext>,
        store: Option<(PathBuf, String)>,
        periods: Periods,
    ) -> Self {
        Self {
            header: fused.model_header().clone(),
            policy: stock.batch_policy(),
            nets: Mutex::new([Some(fused), Some(stock)]),
            periods,
            state: Mutex::new(State {
                current: 0,
                busy: 0.0,
                samples: [Vec::new(), Vec::new()],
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

    /// The net to run next: the one decided on, or the one being measured.
    fn next(&self) -> usize {
        let st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match st.decision {
            Some(d) => usize::from(d.choice == Choice::Stock),
            None => st.current,
        }
    }

    /// Records a call of net `i` that took `secs` for `batch` positions. Once the net has run
    /// for its periods, the other runs; once both have, the faster is kept and the other is
    /// dropped, once each server thread has dropped its handle on it. A call that began before
    /// the switch to the other net is not counted.
    fn record(&self, i: usize, secs: f64, batch: usize) {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.decision.is_some() || i != st.current {
            return;
        }
        let p = self.periods;
        // Only a call that began after the net settled is timed, so that one long call across
        // the end of the settling does not bring in a clock still falling.
        let settled = st.busy >= p.settle;
        st.busy += secs;
        if settled {
            #[expect(clippy::cast_precision_loss, reason = "a batch's size")]
            st.samples[i].push(secs / batch.max(1) as f64);
        }
        if st.busy < p.settle + p.measure || st.samples[i].len() < p.min_samples {
            return;
        }
        if i == 0 {
            st.current = 1;
            st.busy = 0.0;
            return;
        }
        let Some(d) = decide(&st.samples[0], &st.samples[1], p.min_samples) else {
            return;
        };
        st.decision = Some(d);
        drop(st);
        self.conclude(d);
    }

    /// Decides on what was timed when the measuring took too long: on the medians if both
    /// nets have samples, else for the other net if the one being measured has not finished.
    fn decide_now(&self) {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if st.decision.is_some() {
            return;
        }
        let d = decide(&st.samples[0], &st.samples[1], 1).unwrap_or_else(|| Decision {
            choice: if st.current == 0 {
                Choice::Stock
            } else {
                Choice::Fused
            },
            fused_ms: median(st.samples[0].clone()) * 1000.0,
            stock_ms: median(st.samples[1].clone()) * 1000.0,
        });
        st.decision = Some(d);
        drop(st);
        self.conclude(d);
    }

    /// Measures both nets on `input` from one thread, each for its periods, and returns the
    /// decision, which is also saved.
    ///
    /// # Errors
    ///
    /// A net failed to evaluate.
    pub(crate) fn measure(
        self: &Arc<Self>,
        input: &NetInput<'_>,
    ) -> Result<Decision, BackendError> {
        self.measure_for(input, MAX_MEASURE_SECS)
    }

    /// [`Self::measure`], deciding on what was timed after `max_secs`.
    fn measure_for(
        self: &Arc<Self>,
        input: &NetInput<'_>,
        max_secs: f64,
    ) -> Result<Decision, BackendError> {
        let params = HandleParams {
            max_batch_size: input.batch,
            server_thread_idx: 0,
        };
        let mut handle = Arc::clone(self).create_handle(&params)?;
        let start = Instant::now();
        while self.decision().is_none() {
            if start.elapsed().as_secs_f64() > max_secs {
                self.decide_now();
                break;
            }
            handle.get_output(input)?;
        }
        self.decision()
            .ok_or_else(|| BackendError("the Metal nets were not measured".into()))
    }

    /// The net decided on.
    pub(crate) fn chosen(&self) -> Option<Arc<dyn ComputeContext>> {
        let d = self.decision()?;
        let i = usize::from(d.choice == Choice::Stock);
        self.nets.lock().unwrap_or_else(PoisonError::into_inner)[i].clone()
    }

    /// Drops the net not chosen and saves the decision.
    fn conclude(&self, d: Decision) {
        let loser = usize::from(d.choice == Choice::Fused);
        self.nets.lock().unwrap_or_else(PoisonError::into_inner)[loser] = None;
        if let Some((path, key)) = &self.store {
            // The decision stands for this run even if it cannot be saved.
            let _ = save(path, key, d);
        }
    }
}

impl ComputeContext for AutoSelect {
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
        self.policy
    }

    /// The model as both nets run it, neither of which changes its outputs' scale.
    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        let nets = self
            .nets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let [fused, stock] = nets.map(|net| net.map(|n| n.create_handle(params)).transpose());
        Ok(Box::new(AutoHandle {
            handles: [fused?, stock?],
            auto: self,
        }))
    }
}

/// One server thread's handles on both nets, until the faster is known.
struct AutoHandle {
    handles: [Option<Box<dyn ComputeHandle>>; 2],
    auto: Arc<AutoSelect>,
}

impl ComputeHandle for AutoHandle {
    fn is_using_fp16(&self) -> bool {
        self.handles.iter().flatten().any(|h| h.is_using_fp16())
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let i = self.auto.next();
        let handle = self.handles[i]
            .as_mut()
            .ok_or_else(|| BackendError("no Metal net".into()))?;
        let start = Instant::now();
        let out = handle.get_output(input)?;
        self.auto
            .record(i, start.elapsed().as_secs_f64(), input.batch);
        if let Some(d) = self.auto.decision() {
            self.handles[usize::from(d.choice == Choice::Fused)] = None;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::backend::SharedHandle;
    use std::time::Duration;

    /// A net that takes `delay` per call and gives `tag` as its value.
    struct Slow {
        delay: Duration,
        tag: f32,
        header: ModelHeader,
        policy: BatchPolicy,
    }

    impl Slow {
        fn new(delay: Duration, tag: f32) -> Arc<Self> {
            Self::with_policy(delay, tag, BatchPolicy::Dynamic)
        }

        fn with_policy(delay: Duration, tag: f32, policy: BatchPolicy) -> Arc<Self> {
            let header = ModelHeader::made_up();
            Arc::new(Self {
                delay,
                tag,
                header,
                policy,
            })
        }

        fn run(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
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

    impl ComputeContext for Slow {
        fn name(&self) -> &'static str {
            "slow"
        }
        fn device(&self) -> String {
            format!("slow {}", self.tag)
        }
        fn batch_policy(&self) -> BatchPolicy {
            self.policy
        }
        fn model_header(&self) -> &ModelHeader {
            &self.header
        }
        fn create_handle(
            self: Arc<Self>,
            _: &HandleParams,
        ) -> Result<Box<dyn ComputeHandle>, BackendError> {
            // The faster stands for Metal Fused, in fp16.
            let using_fp16 = self.tag < 2.0;
            Ok(Box::new(SharedHandle::new(self, Self::run, using_fp16)))
        }
    }

    /// Periods short enough for a test: 2 ms not timed, then 4 ms and at least 3 samples.
    const TEST_PERIODS: Periods = Periods {
        settle: 0.002,
        measure: 0.004,
        min_samples: 3,
    };

    /// The most calls a test makes while the nets are measured, so that a failure to decide
    /// ends the test rather than hanging it.
    const MAX_MEASURING_CALLS: usize = 10_000;

    /// The values `handle` gives, one call at a time, until `auto` has decided.
    fn until_decided(auto: &AutoSelect, handle: &mut dyn ComputeHandle) -> Vec<f32> {
        let mut values = Vec::new();
        while auto.decision().is_none() {
            assert!(values.len() < MAX_MEASURING_CALLS, "no decision");
            values.extend(run(handle, 1));
        }
        values
    }

    fn handle(auto: &Arc<AutoSelect>) -> Box<dyn ComputeHandle> {
        let params = HandleParams {
            max_batch_size: 1,
            server_thread_idx: 0,
        };
        Arc::clone(auto).create_handle(&params).unwrap()
    }

    fn run(handle: &mut dyn ComputeHandle, n: usize) -> Vec<f32> {
        let input = NetInput {
            batch: 1,
            x_len: 1,
            y_len: 1,
            spatial: &[],
            global: &[],
            meta: None,
        };
        (0..n)
            .map(|_| handle.get_output(&input).unwrap().value[0])
            .collect()
    }

    #[test]
    fn the_faster_is_kept_and_saved() {
        let dir = std::env::temp_dir().join(format!("krs-autoselect-{}", std::process::id()));
        let path = dir.join("autoselect.txt");
        // A hundredfold apart, so that a busy machine stretching some sleeps does not turn
        // the medians round.
        let fused = Slow::new(Duration::from_micros(100), 1.0);
        let stock = Slow::new(Duration::from_millis(10), 2.0);
        let dropped = Arc::downgrade(&stock);
        let auto = Arc::new(AutoSelect::with_periods(
            fused,
            stock,
            Some((path.clone(), "k1".into())),
            TEST_PERIODS,
        ));
        let (mut first, mut second) = (handle(&auto), handle(&auto));
        let values = until_decided(&auto, first.as_mut());
        assert!(values.contains(&2.0), "both ran while measuring");
        let d = auto.decision().unwrap();
        assert_eq!(d.choice, Choice::Fused);
        assert!(run(first.as_mut(), 5).iter().all(|&v| v == 1.0));
        assert!(first.is_using_fp16());
        // The other server thread's handle still holds the slower net, until it runs again.
        assert!(dropped.upgrade().is_some());
        assert!(run(second.as_mut(), 1).iter().all(|&v| v == 1.0));
        assert!(dropped.upgrade().is_none(), "the slower net is dropped");
        assert!(run(handle(&auto).as_mut(), 1).iter().all(|&v| v == 1.0));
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
    fn the_policy_is_katagos_nets() {
        let fixed = BatchPolicy::FixedShape;
        let fused = Slow::new(Duration::ZERO, 1.0);
        let stock = Slow::with_policy(Duration::ZERO, 2.0, fixed);
        assert_eq!(AutoSelect::new(fused, stock, None).batch_policy(), fixed);
        let fused = Slow::new(Duration::ZERO, 1.0);
        let stock = Slow::new(Duration::ZERO, 2.0);
        let dynamic = AutoSelect::new(fused, stock, None).batch_policy();
        assert_eq!(dynamic, BatchPolicy::Dynamic);
    }

    #[test]
    fn each_net_runs_for_a_period_of_its_own() {
        let fused = Slow::new(Duration::from_micros(200), 1.0);
        let stock = Slow::new(Duration::from_millis(1), 2.0);
        let auto = Arc::new(AutoSelect::with_periods(fused, stock, None, TEST_PERIODS));
        let mut h = handle(&auto);
        let values = until_decided(&auto, h.as_mut());
        // Metal Fused first, then KataGo's net, never back.
        let switch = values.iter().position(|&v| v == 2.0).unwrap();
        assert!(switch > 0);
        assert!(values[switch..].iter().all(|&v| v == 2.0), "{values:?}");
        let st = auto.state.lock().unwrap();
        // The calls while each net settled are not timed.
        assert!(st.samples[0].len() < switch);
        assert!(st.samples[1].len() < values.len() - switch);
        assert!(st.samples[1].len() >= TEST_PERIODS.min_samples);
    }

    #[test]
    fn a_call_from_before_the_switch_is_not_counted() {
        let fused = Slow::new(Duration::ZERO, 1.0);
        let stock = Slow::new(Duration::ZERO, 2.0);
        let auto = AutoSelect::with_periods(fused, stock, None, TEST_PERIODS);
        auto.state.lock().unwrap().current = 1;
        auto.record(0, 1.0, 1);
        let st = auto.state.lock().unwrap();
        assert!(st.samples[0].is_empty());
        assert!(st.busy.abs() < f64::EPSILON);
    }

    #[test]
    fn the_start_measures_both_and_keeps_the_faster() {
        let dir = std::env::temp_dir().join(format!("krs-autoselect-start-{}", std::process::id()));
        let path = dir.join("autoselect.txt");
        let fused = Slow::new(Duration::from_micros(100), 1.0);
        let stock = Slow::new(Duration::from_millis(10), 2.0);
        let store = Some((path.clone(), "k".into()));
        let auto = Arc::new(AutoSelect::with_periods(fused, stock, store, TEST_PERIODS));
        let input = MeasureInput::blank((1, 1), 1, 0, 0);
        let d = auto.measure_for(&input.input(), 60.0).unwrap();
        assert_eq!(d.choice, Choice::Fused);
        assert_eq!(auto.chosen().unwrap().device(), "slow 1");
        assert_eq!(load(&path, "k").map(|d| d.choice), Some(Choice::Fused));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_measuring_that_takes_too_long_decides_on_what_was_timed() {
        let input = MeasureInput::blank((1, 1), 1, 0, 0);
        // Metal Fused never finishes its period: KataGo's net is kept.
        let long = Periods {
            settle: 1e9,
            measure: 1.0,
            min_samples: 1,
        };
        let fused = Slow::new(Duration::from_millis(1), 1.0);
        let stock = Slow::new(Duration::ZERO, 2.0);
        let auto = Arc::new(AutoSelect::with_periods(fused, stock, None, long));
        let d = auto.measure_for(&input.input(), 0.02).unwrap();
        assert_eq!(d.choice, Choice::Stock);
        // Both were timed, KataGo's net without finishing: the medians decide.
        let fused_only = Periods {
            settle: 0.0,
            measure: 0.002,
            min_samples: 1,
        };
        let fused = Slow::new(Duration::from_micros(100), 1.0);
        let stock = Slow::new(Duration::from_millis(10), 2.0);
        let auto = Arc::new(AutoSelect::with_periods(fused, stock, None, fused_only));
        auto.state.lock().unwrap().samples[1].push(0.01);
        auto.state.lock().unwrap().current = 1;
        auto.state.lock().unwrap().samples[0].push(0.0001);
        let d = auto.measure_for(&input.input(), 0.0).unwrap();
        assert_eq!(d.choice, Choice::Fused);
    }

    #[test]
    fn the_made_up_positions_are_empty_boards() {
        let input = MeasureInput::blank((3, 2), 4, 5, 0);
        let i = input.input();
        assert_eq!((i.batch, i.x_len, i.y_len), (MEASURE_BATCH, 3, 2));
        assert_eq!(i.spatial.len(), MEASURE_BATCH * 3 * 2 * 4);
        let on_board = i.spatial.iter().step_by(4).all(|&v| v == 1.0);
        assert!(on_board);
        assert_eq!(
            i.spatial.iter().sum::<f32>(),
            (MEASURE_BATCH * 3 * 2) as f32
        );
        assert_eq!(i.global.len(), MEASURE_BATCH * 5);
        assert!(i.meta.is_none());
        let with_meta = MeasureInput::blank((1, 1), 1, 0, 3);
        assert_eq!(
            with_meta.input().meta.map(<[f32]>::len),
            Some(MEASURE_BATCH * 3)
        );
    }

    #[test]
    fn metal_fused_must_be_a_tenth_faster() {
        let n = MIN_SAMPLES;
        let s = vec![1.0; n];
        assert_eq!(decide(&s, &s, n).unwrap().choice, Choice::Stock);
        let close = vec![0.95; n];
        assert_eq!(decide(&close, &s, n).unwrap().choice, Choice::Stock);
        let f = vec![0.85; n];
        assert_eq!(decide(&f, &s, n).unwrap().choice, Choice::Fused);
        assert_eq!(decide(&f[1..], &s, n), None);
    }
}
