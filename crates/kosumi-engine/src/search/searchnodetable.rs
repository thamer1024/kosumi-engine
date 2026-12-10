//! The table of the search's nodes by hash, for finding transpositions. KataGo 1.18.1
//! `cpp/search/searchnodetable.h` and `searchnodetable.cpp`.
//!
//! KataGo keeps the maps and a `MutexPool` side by side and locks shard `i`'s mutex before
//! touching `entries[i]`; here each shard's map sits in its mutex, which is the same locking.

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::searchnode::SearchNode;
use crate::core::hash::Hash128;

/// The nodes of one shard. KataGo `std::map<Hash128,SearchNode*>`: the table owns them.
pub(crate) type NodeMap = BTreeMap<Hash128, *mut SearchNode>;

/// KataGo `SearchNodeTable`.
#[derive(Debug)]
pub(crate) struct SearchNodeTable {
    pub entries: Box<[Mutex<NodeMap>]>,
    pub num_shards: u32,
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
        }
    }

    /// KataGo `SearchNodeTable::getIndex`.
    pub(crate) fn get_index(&self, hash: u64) -> u32 {
        let mask = u64::from(self.num_shards - 1); // Always a power of two
        u32::try_from(hash & mask).expect("masked below num_shards")
    }

    /// KataGo `Search::deleteAllTableNodesMulithreaded`, on one thread: frees every node.
    pub(crate) fn delete_all(&mut self) {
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
}
