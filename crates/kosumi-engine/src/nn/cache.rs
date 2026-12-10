//! The cache of net evaluations. KataGo 1.18.1 `cpp/neuralnet/nneval.cpp` `NNCacheTable`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use super::eval::NNOutput;
use crate::core::hash::Hash128;

/// A table of `2^size_power_of_two` slots, one evaluation each, chosen by the low bits of
/// the hash; a new evaluation replaces the old one in its slot. KataGo `NNCacheTable`, which
/// allocates every slot at once; this keeps only the slots in use, with the same contents.
#[derive(Debug)]
pub(crate) struct NNCache {
    mask: u64,
    slots: Mutex<HashMap<u64, (Hash128, Arc<NNOutput>)>>,
}

impl NNCache {
    /// An empty table. KataGo `NNCacheTable::NNCacheTable`.
    pub fn new(size_power_of_two: u32) -> Self {
        let mask = if size_power_of_two >= 64 {
            u64::MAX
        } else {
            (1u64 << size_power_of_two) - 1
        };
        Self {
            mask,
            slots: Mutex::new(HashMap::new()),
        }
    }

    /// The evaluation stored for `hash`. KataGo `NNCacheTable::get`.
    pub fn get(&self, hash: Hash128) -> Option<Arc<NNOutput>> {
        let slots = self.slots.lock().unwrap_or_else(PoisonError::into_inner);
        slots
            .get(&(hash.hash0 & self.mask))
            .filter(|(h, _)| *h == hash)
            .map(|(_, out)| Arc::clone(out))
    }

    /// Stores an evaluation, replacing what was in its slot. KataGo `NNCacheTable::set`.
    pub fn set(&self, hash: Hash128, output: Arc<NNOutput>) {
        let old = self
            .slots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(hash.hash0 & self.mask, (hash, output));
        // Freed outside the lock, as KataGo does.
        drop(old);
    }

    /// Empties the table. KataGo `NNCacheTable::clear`.
    pub fn clear(&self) {
        let old = std::mem::take(&mut *self.slots.lock().unwrap_or_else(PoisonError::into_inner));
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

    #[test]
    fn a_slot_holds_the_last_evaluation() {
        let cache = NNCache::new(4);
        let a = Hash128::new(0x13, 1);
        let b = Hash128::new(0x23, 2);
        cache.set(a, output(1.0));
        assert_eq!(cache.get(a).unwrap().white_lead, 1.0);
        assert!(cache.get(b).is_none());
        // Same low bits: b replaces a.
        cache.set(b, output(2.0));
        assert!(cache.get(a).is_none());
        assert_eq!(cache.get(b).unwrap().white_lead, 2.0);
        cache.clear();
        assert!(cache.get(b).is_none());
    }
}
