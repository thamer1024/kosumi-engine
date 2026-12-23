//! The table of the search's nodes by hash, for finding transpositions. KataGo 1.18.1
//! `cpp/search/searchnodetable.h` and `searchnodetable.cpp`.
//!
//! KataGo keeps the maps and a `MutexPool` side by side and locks shard `i`'s mutex before
//! touching `entries[i]`; here each shard's map sits in its mutex, which is the same locking.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::filled::{FILLED_SHARDS_REMEMBERED, FilledShards};
use super::searchnode::SearchNode;
use crate::core::hash::Hash128;

/// The nodes of one shard. KataGo `std::map<Hash128,SearchNode*>`: the table owns them.
pub(crate) type NodeMap = BTreeMap<Hash128, *mut SearchNode>;

/// KataGo `SearchNodeTable`.
#[derive(Debug)]
pub(crate) struct SearchNodeTable {
    pub entries: Box<[Mutex<NodeMap>]>,
    pub num_shards: u32,
    /// The shards nodes were put in since the table was last emptied. Not in KataGo.
    filled: FilledShards,
}

// SAFETY: the raw node pointers are owned by the table and only touched under the shard's
// lock or with `&mut`; `SearchNode` itself is `Sync`.
unsafe impl Send for SearchNodeTable {}
// SAFETY: as for `Send`.
unsafe impl Sync for SearchNodeTable {}

impl SearchNodeTable {
    /// KataGo `SearchNodeTable::SearchNodeTable`.
    pub(crate) fn new(num_shards_power_of_two: u32) -> Self {
        let num_shards = 1u32 << num_shards_power_of_two;
        Self {
            entries: (0..num_shards)
                .map(|_| Mutex::new(NodeMap::new()))
                .collect(),
            num_shards,
            filled: FilledShards::new(FILLED_SHARDS_REMEMBERED),
        }
    }

    /// Notes that a node was put in shard `shard`, as must be done for every node put in
    /// `entries`, so that [`Self::delete_few`] finds it.
    pub(crate) fn note_filled(&self, shard: u32) {
        self.filled.note(shard);
    }

    /// Frees every node on this thread by looking only at the shards nodes were put in, if
    /// few enough were put in for those to be known. Otherwise frees none and returns
    /// `false`: then every shard is to be freed, which also frees what this call left.
    pub(crate) fn delete_few(&mut self) -> bool {
        let Some(filled) = self.filled.take() else {
            return false;
        };
        for shard in filled {
            let map = self.entries[shard as usize]
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (_, node) in std::mem::take(map) {
                // SAFETY: the table owns its nodes, made with `Box::into_raw`, and `&mut self`
                // means no thread reads them.
                drop(unsafe { Box::from_raw(node) });
            }
        }
        true
    }

    /// KataGo `SearchNodeTable::getIndex`.
    pub(crate) fn get_index(&self, hash: u64) -> u32 {
        let mask = u64::from(self.num_shards - 1); // Always a power of two
        u32::try_from(hash & mask).expect("masked below num_shards")
    }

    /// Frees the nodes of the shards `shards`. One thread's part of KataGo
    /// `Search::deleteAllTableNodesMulithreaded`.
    ///
    /// # Safety
    ///
    /// No thread may read or free a node of these shards during or after the call.
    pub(crate) unsafe fn delete_shards(&self, shards: std::ops::Range<usize>) {
        for shard in &self.entries[shards] {
            let mut map = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (_, node) in std::mem::take(&mut *map) {
                // SAFETY: the table owns its nodes, made with `Box::into_raw`, and the caller
                // promises that nothing else touches them.
                drop(unsafe { Box::from_raw(node) });
            }
        }
    }

    /// Frees every node, on one thread.
    pub(crate) fn delete_all(&mut self) {
        self.filled.take();
        for shard in &mut self.entries {
            let map = shard
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (_, node) in std::mem::take(map) {
                // SAFETY: the table owns its nodes, made with `Box::into_raw`, and `&mut self`
                // means no thread reads them.
                drop(unsafe { Box::from_raw(node) });
            }
        }
    }
}

impl Drop for SearchNodeTable {
    fn drop(&mut self) {
        self.delete_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::board::Player;

    #[test]
    fn index_masks_the_low_bits() {
        let table = SearchNodeTable::new(4);
        assert_eq!(table.entries.len(), 16);
        assert_eq!(table.get_index(0x1234_5678), 8);
    }

    #[test]
    fn the_table_frees_its_nodes() {
        let mut table = SearchNodeTable::new(2);
        let h = Hash128::new(3, 7);
        let node = Box::into_raw(Box::new(SearchNode::new(Player::Black, false, 0, h)));
        let idx = table.get_index(h.hash0) as usize;
        table.entries[idx].lock().unwrap().insert(h, node);
        table.delete_all();
        assert!(table.entries[idx].lock().unwrap().is_empty());
    }

    /// Puts a node of hash `hash0` in `table`, as the search does.
    fn put(table: &SearchNodeTable, hash0: u64) {
        let h = Hash128::new(hash0, 7);
        let node = Box::into_raw(Box::new(SearchNode::new(Player::Black, false, 0, h)));
        let idx = table.get_index(h.hash0);
        table.entries[idx as usize].lock().unwrap().insert(h, node);
        table.note_filled(idx);
    }

    fn is_empty(table: &SearchNodeTable) -> bool {
        table.entries.iter().all(|s| s.lock().unwrap().is_empty())
    }

    #[test]
    fn a_few_nodes_are_freed_by_their_shards() {
        let mut table = SearchNodeTable::new(4);
        // Two of the three share a shard.
        for hash0 in [1, 2, 18] {
            put(&table, hash0);
        }
        assert!(table.delete_few());
        assert!(is_empty(&table));
        // Nothing is left to free a second time.
        assert!(table.delete_few());
    }

    /// One node more than are remembered: nothing is freed, and the full walk frees them.
    #[test]
    fn too_many_nodes_are_left_to_the_full_walk() {
        let mut table = SearchNodeTable::new(4);
        for hash0 in 0..=FILLED_SHARDS_REMEMBERED as u64 {
            put(&table, hash0);
        }
        assert!(!table.delete_few());
        assert!(!is_empty(&table));
        // SAFETY: nothing else has the table.
        unsafe { table.delete_shards(0..16) };
        assert!(is_empty(&table));
        put(&table, 3);
        assert!(table.delete_few());
        assert!(is_empty(&table));
    }
}
