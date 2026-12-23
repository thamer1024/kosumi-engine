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

/// The runs since the last report whose batch was as large as the one before (`same`) or not
/// (`changed`), with the milliseconds they took.
#[derive(Debug, Default)]
struct Runs {
    count: u64,
    ms: f64,
}

impl Runs {
    /// The average milliseconds of a run, 0 without any.
    fn average(&self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "counts up to 1000")]
        let n = self.count.max(1) as f64;
        self.ms / n
    }
}

/// How large a server thread's batches are and how often the size changes from one batch to the
/// next, with the time of the runs after a change and of the others, reported and cleared every
/// [`REPORT_EVERY`] batches. A backend may prepare again for a batch of another size (TensorRT's
/// execution context does), so a queue that hands over sizes that change runs slower than one
/// that hands over the same rows in batches of one size.
#[derive(Debug, Default)]
pub(crate) struct BatchSizes {
    /// The rows of the batch before, 0 before the first.
    last: usize,
    rows: u64,
    same: Runs,
    changed: Runs,
}

impl BatchSizes {
    /// Adds one batch of `rows` positions whose run took `ms` milliseconds. The first batch
    /// counts as a change.
    pub(crate) fn add(&mut self, rows: usize, ms: f64) {
        let runs = if rows == self.last {
            &mut self.same
        } else {
            &mut self.changed
        };
        runs.count += 1;
        runs.ms += ms;
        self.rows += u64::try_from(rows).unwrap_or(u64::MAX);
        self.last = rows;
        if self.same.count + self.changed.count == REPORT_EVERY {
            crate::messages::note(self.report());
            *self = Self {
                last: rows,
                ..Self::default()
            };
        }
    }

    /// The averages, as `NN profile batch sizes: ...`.
    fn report(&self) -> String {
        let batches = self.same.count + self.changed.count;
        #[expect(clippy::cast_precision_loss, reason = "counts up to 1000 batches")]
        let rows_per_batch = self.rows as f64 / batches.max(1) as f64;
        format!(
            "NN profile batch sizes: {rows_per_batch:.3} rows a batch, size changed in {} of \
             {batches}, run {:.3} ms after a change, {:.3} ms otherwise",
            self.changed.count,
            self.changed.average(),
            self.same.average()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_sizes_count_changes_and_average_their_runs_apart() {
        let mut sizes = BatchSizes::default();
        // 2 (the first, a change), 2, 3 (a change), 3.
        for (rows, ms) in [(2, 9.0), (2, 1.0), (3, 7.0), (3, 2.0)] {
            sizes.add(rows, ms);
        }
        assert_eq!(
            sizes.report(),
            "NN profile batch sizes: 2.500 rows a batch, size changed in 2 of 4, \
             run 8.000 ms after a change, 1.500 ms otherwise"
        );
    }

    #[test]
    fn batch_sizes_clear_after_a_report_and_keep_the_last_size() {
        let mut sizes = BatchSizes::default();
        for _ in 0..REPORT_EVERY {
            sizes.add(2, 1.0);
        }
        assert_eq!(sizes.rows, 0);
        sizes.add(2, 1.0);
        assert_eq!((sizes.same.count, sizes.changed.count), (1, 0));
    }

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
