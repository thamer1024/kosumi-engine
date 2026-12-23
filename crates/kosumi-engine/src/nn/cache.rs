//! The cache of net evaluations. KataGo 1.19.0 `cpp/neuralnet/nneval.cpp` `NNCacheTable`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use super::eval::NNOutput;
use crate::core::hash::Hash128;

/// Evaluations one bucket holds. KataGo `NNCacheTable::BUCKET_SIZE`. A larger bucket keeps what
/// was used lately for longer, at the cost of a longer look through it. A power of two.
const BUCKET_SIZE: usize = 8;

/// An evaluation in its bucket.
#[derive(Debug)]
struct Entry {
    hash: Hash128,
    /// The bucket's clock when it was last used. Ages are wrapping differences from the clock.
    last_used: u32,
    output: Arc<NNOutput>,
}

/// Up to [`BUCKET_SIZE`] evaluations. KataGo `NNCacheTable::Bucket`.
#[derive(Debug, Default)]
struct Bucket {
    clock: u32,
    entries: Vec<Entry>,
}

impl Bucket {
    fn tick(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn get(&mut self, hash: Hash128) -> Option<Arc<NNOutput>> {
        let i = self.entries.iter().position(|e| e.hash == hash)?;
        let now = self.tick();
        let entry = &mut self.entries[i];
        entry.last_used = now;
        Some(Arc::clone(&entry.output))
    }

    /// Stores an evaluation in the place of the same position, else in an empty place, else in
    /// that of the least recently used, and gives what was there.
    fn set(&mut self, hash: Hash128, output: Arc<NNOutput>) -> Option<Entry> {
        let clock = self.clock;
        let new = Entry {
            hash,
            last_used: self.tick(),
            output,
        };
        let same = self.entries.iter().position(|e| e.hash == hash);
        let target = same.or_else(|| {
            let ages = self.entries.iter().enumerate();
            (self.entries.len() >= BUCKET_SIZE)
                .then(|| ages.max_by_key(|(_, e)| clock.wrapping_sub(e.last_used)))
                .flatten()
                .map(|(i, _)| i)
        });
        if let Some(i) = target {
            Some(std::mem::replace(&mut self.entries[i], new))
        } else {
            self.entries.push(new);
            None
        }
    }
}

/// A table of `2^size_power_of_two` evaluations (at least one bucket) in buckets of
/// [`BUCKET_SIZE`], chosen by the low bits of the hash. In a full bucket, a new evaluation
/// replaces the least recently used. KataGo `NNCacheTable`, which allocates every bucket at
/// once; this keeps only the buckets in use, with the same contents.
#[derive(Debug)]
pub(crate) struct NNCache {
    bucket_mask: u64,
    buckets: Mutex<HashMap<u64, Bucket>>,
}

impl NNCache {
    /// An empty table. KataGo `NNCacheTable::NNCacheTable`.
    pub fn new(size_power_of_two: u32) -> Self {
        let buckets_power_of_two = size_power_of_two.saturating_sub(BUCKET_SIZE.ilog2());
        Self {
            bucket_mask: 1u64
                .checked_shl(buckets_power_of_two)
                .map_or(u64::MAX, |n| n - 1),
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// The evaluation stored for `hash`, now the most recently used of its bucket. KataGo
    /// `NNCacheTable::get`.
    pub fn get(&self, hash: Hash128) -> Option<Arc<NNOutput>> {
        self.buckets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_mut(&(hash.hash0 & self.bucket_mask))?
            .get(hash)
    }

    /// Stores an evaluation. KataGo `NNCacheTable::set`.
    pub fn set(&self, hash: Hash128, output: Arc<NNOutput>) {
        let old = self
            .buckets
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(hash.hash0 & self.bucket_mask)
            .or_default()
            .set(hash, output);
        // Freed outside the lock, as KataGo does.
        drop(old);
    }

    /// Empties the table. KataGo `NNCacheTable::clear`.
    pub fn clear(&self) {
        let old = std::mem::take(&mut *self.buckets.lock().unwrap_or_else(PoisonError::into_inner));
        drop(old);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn output(lead: f32) -> Arc<NNOutput> {
        Arc::new(NNOutput {
            nn_x_len: 1,
            nn_y_len: 1,
            policy_probs: vec![1.0, 0.0],
            white_win_prob: 0.5,
            white_loss_prob: 0.5,
            white_no_result_prob: 0.0,
            white_score_mean: 0.0,
            white_score_mean_sq: 0.0,
            white_lead: lead,
            var_time_left: -1.0,
            shortterm_winloss_error: -1.0,
            shortterm_score_error: -1.0,
            white_owner_map: None,
            policy_optimism_used: 0.0,
            noised_policy_probs: None,
        })
    }

    /// The `i`-th position of bucket 3 of a table of two or more buckets.
    fn hash(i: u64) -> Hash128 {
        Hash128::new(0x3 | i << 32, i)
    }

    fn lead(cache: &NNCache, i: u64) -> Option<f32> {
        cache.get(hash(i)).map(|o| o.white_lead)
    }

    #[test]
    fn a_full_bucket_drops_the_least_recently_used() {
        let cache = NNCache::new(6);
        for i in 0..8u8 {
            cache.set(hash(i.into()), output(f32::from(i)));
        }
        // Using 0 and storing 5 again in its place leaves 1 the oldest, then 2.
        assert_eq!(lead(&cache, 0), Some(0.0));
        cache.set(hash(5), output(10.0));
        cache.set(hash(8), output(8.0));
        assert_eq!(lead(&cache, 1), None);
        cache.set(hash(9), output(9.0));
        assert_eq!(lead(&cache, 2), None);
        for (i, expected) in [(0, 0.0), (3, 3.0), (5, 10.0), (7, 7.0), (8, 8.0), (9, 9.0)] {
            assert_eq!(lead(&cache, i), Some(expected), "{i}");
        }
        cache.clear();
        assert_eq!(lead(&cache, 0), None);
    }

    #[test]
    fn other_buckets_are_left_alone() {
        let cache = NNCache::new(4);
        let other = Hash128::new(0x2, 0);
        cache.set(other, output(-1.0));
        for i in 0..20u8 {
            cache.set(hash(i.into()), output(f32::from(i)));
        }
        assert_eq!(cache.get(other).unwrap().white_lead, -1.0);
        assert_eq!(lead(&cache, 11), None);
        assert_eq!(lead(&cache, 12), Some(12.0));
    }

    #[test]
    fn the_smallest_table_is_one_bucket_and_the_clock_may_wrap() {
        let cache = NNCache::new(0);
        for i in 0..8u8 {
            cache.set(Hash128::new(i.into(), 0), output(f32::from(i)));
        }
        assert!((0..8).all(|i| cache.get(Hash128::new(i, 0)).is_some()));

        let mut bucket = Bucket {
            clock: u32::MAX - 4,
            entries: Vec::new(),
        };
        for i in 0..9u8 {
            bucket.set(hash(i.into()), output(f32::from(i)));
        }
        assert!(
            bucket.get(hash(0)).is_none(),
            "the oldest, from before the wrap"
        );
        assert!((1..9).all(|i| bucket.get(hash(i)).is_some()));
    }
}
