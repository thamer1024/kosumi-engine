//! The subtree value bias: how much the search below a move tends to differ from the net's
//! evaluation, shared by nodes after the same local move pattern.
//! KataGo 1.18.1 `cpp/search/subtreevaluebiastable.cpp` and `localpattern.cpp`.

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::filled::{FILLED_SHARDS_REMEMBERED, FilledShards};
use crate::core::hash::Hash128;
use crate::core::rand::Rand;
use crate::game::board::{Board, Loc, MAX_ARR_SIZE, Player};

/// Colors a point can have. KataGo `NUM_BOARD_COLORS`.
const NUM_BOARD_COLORS: usize = 4;
/// Size of the local pattern. KataGo `patternHasher.init(5,5,rand)`.
const PATTERN_LEN: usize = 5;

/// Hashes the points around a move. KataGo `LocalPatternHasher`.
struct LocalPatternHasher {
    local_pattern: Vec<Hash128>,
    pla: Vec<Hash128>,
    atari: Vec<Hash128>,
}

impl LocalPatternHasher {
    /// KataGo `LocalPatternHasher::init`.
    fn new(rand: &mut Rand) -> Self {
        let area = PATTERN_LEN * PATTERN_LEN;
        let mut next = || {
            let h0 = rand.next_u64();
            let h1 = rand.next_u64();
            Hash128::new(h0, h1)
        };
        let local_pattern = (0..NUM_BOARD_COLORS * area).map(|_| next()).collect();
        let pla = (0..NUM_BOARD_COLORS).map(|_| next()).collect();
        let atari = (0..area).map(|_| next()).collect();
        Self {
            local_pattern,
            pla,
            atari,
        }
    }

    /// The hash of the colors and ataris within the pattern around `loc`, and `pla`. KataGo
    /// `LocalPatternHasher::getHash`.
    fn hash(&self, board: &Board, loc: Loc, pla: Player) -> Hash128 {
        let mut hash = self.pla[pla.color() as usize];
        if loc == Loc::PASS || loc == Loc::NULL {
            return hash;
        }
        let radius = (PATTERN_LEN / 2) as i32;
        let x_size = board.x_size();
        let (x, y) = (loc.x(x_size), loc.y(x_size));
        let (x_len, y_len) = (x_size as i32, board.y_size() as i32);
        let (mut dx_min, mut dx_max, mut dy_min, mut dy_max) = (-radius, radius, -radius, radius);
        if x < radius {
            dx_min = -x;
        } else if x >= x_len - radius {
            dx_max = x_len - 1 - x;
        }
        if y < radius {
            dy_min = -y;
        } else if y >= y_len - radius {
            dy_max = y_len - 1 - y;
        }
        for dy in dy_min..=dy_max {
            for dx in dx_min..=dx_max {
                let loc2 = Loc::new((x + dx) as usize, (y + dy) as usize, x_size);
                let xy2 = ((dy + radius) * PATTERN_LEN as i32 + dx + radius) as usize;
                let color = board.color(loc2);
                hash ^= self.local_pattern[color as usize * PATTERN_LEN * PATTERN_LEN + xy2];
                if color.player().is_some() && board.num_liberties(loc2) == 1 {
                    hash ^= self.atari[xy2];
                }
            }
        }
        hash
    }
}

/// The random numbers of the table. KataGo `initIfNeeded` in `subtreevaluebiastable.cpp`.
struct Zobrist {
    pattern_hasher: LocalPatternHasher,
    move_locs: Vec<[Hash128; 2]>,
    ko_ban: Vec<Hash128>,
}

fn zobrist() -> &'static Zobrist {
    static Z: OnceLock<Zobrist> = OnceLock::new();
    Z.get_or_init(|| {
        let mut rand = Rand::from_seed("ValueBiasTable ZOBRIST STUFF");
        let pattern_hasher = LocalPatternHasher::new(&mut rand);
        let move_locs = (0..MAX_ARR_SIZE)
            .map(|_| {
                std::array::from_fn(|_| {
                    let h0 = rand.next_u64();
                    let h1 = rand.next_u64();
                    Hash128::new(h0, h1)
                })
            })
            .collect();
        let mut rand = Rand::from_seed(
            "Reseed ValueBiasTable zobrist so that zobrists don't change when Board::MAX_ARR_SIZE changes",
        );
        let ko_ban = (0..MAX_ARR_SIZE)
            .map(|_| {
                let h0 = rand.next_u64();
                let h1 = rand.next_u64();
                Hash128::new(h0, h1)
            })
            .collect();
        Zobrist {
            pattern_hasher,
            move_locs,
            ko_ban,
        }
    })
}

/// The sums shared by the nodes of one entry. KataGo `SubtreeValueBiasEntry`, whose sums
/// are guarded by its `entryLock` spin lock.
#[derive(Debug, Default)]
pub struct SubtreeValueBiasEntry {
    /// KataGo `entryLock`.
    entry_lock: AtomicBool,
    /// `deltaUtilitySum` and `weightSum`, read and written only under `entry_lock`.
    sums: UnsafeCell<SubtreeValueBiasSums>,
}

/// The sums of a [`SubtreeValueBiasEntry`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SubtreeValueBiasSums {
    /// Sum of the weighted differences between the subtree and the net's utility.
    pub delta_utility_sum: f64,
    /// Sum of the weights.
    pub weight_sum: f64,
}

// SAFETY: `sums` is touched only while `entry_lock` is held (`with_lock`).
unsafe impl Sync for SubtreeValueBiasEntry {}

impl SubtreeValueBiasEntry {
    /// Runs `f` on the sums with the entry's lock held: KataGo's
    /// `while(entry.entryLock.test_and_set(std::memory_order_acquire));` ...
    /// `entry.entryLock.clear(std::memory_order_release);`.
    pub fn with_lock<R>(&self, f: impl FnOnce(&mut SubtreeValueBiasSums) -> R) -> R {
        while self.entry_lock.swap(true, Ordering::Acquire) {
            std::hint::spin_loop();
        }
        // SAFETY: the lock is held, so no other thread touches the sums.
        let r = f(unsafe { &mut *self.sums.get() });
        self.entry_lock.store(false, Ordering::Release);
        r
    }
}

/// One shard of a [`SubtreeValueBiasTable`].
type EntryMap = BTreeMap<Hash128, Arc<SubtreeValueBiasEntry>>;

/// The entries of one search, by the hash of the last two moves and the pattern around the
/// last. KataGo `SubtreeValueBiasTable`, whose shards each sit under a mutex of its pool;
/// here each shard's map is in its mutex.
#[derive(Debug)]
pub struct SubtreeValueBiasTable {
    entries: Box<[Mutex<EntryMap>]>,
    /// The shards entries were made in and may still be in. Not in KataGo.
    filled: FilledShards,
}

impl SubtreeValueBiasTable {
    /// KataGo `SubtreeValueBiasTable::SubtreeValueBiasTable`.
    #[must_use]
    pub fn new(num_shards: u32) -> Self {
        Self::with_remembered(num_shards, FILLED_SHARDS_REMEMBERED)
    }

    /// A table that remembers the shards of up to `remembered` new entries.
    fn with_remembered(num_shards: u32, remembered: usize) -> Self {
        Self {
            entries: (0..num_shards.max(1))
                .map(|_| Mutex::new(BTreeMap::new()))
                .collect(),
            filled: FilledShards::new(remembered),
        }
    }

    /// KataGo `SubtreeValueBiasTable::clearUnusedSynchronous`.
    ///
    /// KataGo looks at every shard; this looks only at those entries were made in, when few
    /// enough were made for those to be known. The entries removed are the same.
    pub fn clear_unused_synchronous(&mut self) {
        let shards = match self.filled.take() {
            Some(mut filled) => {
                filled.sort_unstable();
                filled.dedup();
                filled
            }
            None => (0..u32::try_from(self.entries.len()).expect("a u32 of shards")).collect(),
        };
        for shard in shards {
            let map = self.entries[shard as usize]
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner);
            map.retain(|_, e| Arc::strong_count(e) > 1);
            // An entry still held is looked at again by the next clearing.
            if !map.is_empty() {
                self.filled.note(shard);
            }
        }
    }

    /// The entry for a move to `prev_move_loc` by `pla` on `prev_board`, after the move to
    /// `parent_prev_move_loc`. KataGo `SubtreeValueBiasTable::get`.
    pub fn get(
        &self,
        pla: Player,
        parent_prev_move_loc: Loc,
        prev_move_loc: Loc,
        prev_board: &Board,
    ) -> Arc<SubtreeValueBiasEntry> {
        let z = zobrist();
        let mut hash = z.move_locs[parent_prev_move_loc.i()][0] ^ z.move_locs[prev_move_loc.i()][1];
        hash ^= z.pattern_hasher.hash(prev_board, prev_move_loc, pla);
        if prev_board.ko_loc() != Loc::NULL {
            hash ^= z.ko_ban[prev_board.ko_loc().i()];
        }
        let sub_map_idx = usize::try_from(hash.hash0 % self.entries.len() as u64)
            .expect("below the number of shards");
        let mut map = self.entries[sub_map_idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let entry = map.entry(hash).or_insert_with(|| {
            self.filled
                .note(u32::try_from(sub_map_idx).expect("a u32 of shards"));
            Arc::default()
        });
        Arc::clone(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::board::Color;

    #[test]
    fn same_pattern_shares_an_entry() {
        let mut board = Board::new(9, 9).unwrap();
        let mut table = SubtreeValueBiasTable::new(16);
        let a = Loc::new(2, 2, 9);
        let b = Loc::new(4, 4, 9);
        let first = table.get(Player::Black, a, b, &board);
        let same = |x: &Arc<SubtreeValueBiasEntry>| Arc::ptr_eq(x, &first);
        assert!(same(&table.get(Player::Black, a, b, &board)));
        assert!(!same(&table.get(Player::White, a, b, &board)));
        board.set_stone(Loc::new(5, 4, 9), Color::White);
        assert!(!same(&table.get(Player::Black, a, b, &board)));
        // A stone outside the 5×5 pattern does not change it.
        let mut far = Board::new(9, 9).unwrap();
        far.set_stone(Loc::new(8, 8, 9), Color::White);
        assert!(same(&table.get(Player::Black, a, b, &far)));
        first.with_lock(|e| e.weight_sum = 1.0);
        drop(first);
        table.clear_unused_synchronous();
        let again = table.get(Player::Black, a, b, &far);
        assert!(again.with_lock(|e| e.weight_sum) == 0.0);
    }

    fn num_entries(table: &SubtreeValueBiasTable) -> usize {
        let len = |s: &Mutex<EntryMap>| s.lock().unwrap().len();
        table.entries.iter().map(len).sum()
    }

    /// An entry still held stays through a clearing, and the clearing after it is let go
    /// removes it.
    #[test]
    fn a_held_entry_is_cleared_once_let_go() {
        let board = Board::new(9, 9).unwrap();
        let mut table = SubtreeValueBiasTable::new(16);
        let (a, b) = (Loc::new(2, 2, 9), Loc::new(4, 4, 9));
        let held = table.get(Player::Black, a, b, &board);
        drop(table.get(Player::White, a, b, &board));
        table.clear_unused_synchronous();
        assert_eq!(num_entries(&table), 1);
        assert!(Arc::ptr_eq(&held, &table.get(Player::Black, a, b, &board)));
        drop(held);
        table.clear_unused_synchronous();
        assert_eq!(num_entries(&table), 0);
    }

    /// More entries than are remembered: every shard is cleared.
    #[test]
    fn many_entries_are_cleared_from_every_shard() {
        let board = Board::new(9, 9).unwrap();
        let mut table = SubtreeValueBiasTable::with_remembered(16, 2);
        let a = Loc::new(2, 2, 9);
        for x in 3..7 {
            drop(table.get(Player::Black, a, Loc::new(x, 4, 9), &board));
        }
        let held = table.get(Player::White, a, Loc::new(4, 4, 9), &board);
        assert_eq!(num_entries(&table), 5);
        table.clear_unused_synchronous();
        assert_eq!(num_entries(&table), 1);
        drop(held);
        table.clear_unused_synchronous();
        assert_eq!(num_entries(&table), 0);
    }
}
