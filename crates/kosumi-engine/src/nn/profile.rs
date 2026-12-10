//! Average times of the steps of NN evaluations, written to standard error, with
//! `KOSUMI_NN_PROFILE=1`. Not in KataGo: for finding where a backend's batches spend their
//! time when they are slower than KataGo's (`DIFFERENCES.md`).

use std::sync::OnceLock;
use std::time::Instant;

/// How many records each report averages.
const REPORT_EVERY: u64 = 1000;

/// Whether `KOSUMI_NN_PROFILE` is `1`, read once.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("KOSUMI_NN_PROFILE").as_deref() == Ok("1"))
}

/// Milliseconds from `from` to `to`.
pub(crate) fn ms(from: Instant, to: Instant) -> f64 {
    to.duration_since(from).as_secs_f64() * 1000.0
}

/// Sums of the times of named steps, reported and cleared every [`REPORT_EVERY`] records.
#[derive(Debug)]
pub(crate) struct Steps {
    label: &'static str,
    names: &'static [&'static str],
    sums: Vec<f64>,
    count: u64,
}

impl Steps {
    /// Steps called `names`, reported under `label`.
    pub(crate) fn new(label: &'static str, names: &'static [&'static str]) -> Self {
        Self {
            label,
            names,
            sums: vec![0.0; names.len()],
            count: 0,
        }
    }

    /// Adds one record, the milliseconds of each step in the order of the names.
    pub(crate) fn add(&mut self, times: &[f64]) {
        debug_assert_eq!(times.len(), self.names.len(), "one time per step");
        for (sum, t) in self.sums.iter_mut().zip(times) {
            *sum += t;
        }
        self.count += 1;
        if self.count == REPORT_EVERY {
            crate::messages::note(self.report());
            self.sums.fill(0.0);
            self.count = 0;
        }
    }

    /// The averages, as `label: name 0.123 ms, ...`.
    fn report(&self) -> String {
        #[expect(clippy::cast_precision_loss, reason = "counts up to 1000")]
        let n = self.count.max(1) as f64;
        let steps: Vec<String> = self
            .names
            .iter()
            .zip(&self.sums)
            .map(|(name, sum)| format!("{name} {:.3}", sum / n))
            .collect();
        format!("NN profile {}: {} ms", self.label, steps.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_averages_and_clears_after_a_report() {
        let mut steps = Steps::new("test", &["a", "b"]);
        steps.add(&[1.0, 3.0]);
        steps.add(&[2.0, 5.0]);
        assert_eq!(steps.report(), "NN profile test: a 1.500, b 4.000 ms");
        for _ in 2..REPORT_EVERY {
            steps.add(&[0.0, 0.0]);
        }
        assert_eq!(steps.count, 0);
        assert!(steps.sums.iter().all(|&s| s == 0.0));
    }
}
