//! The shards of a table that were written to since it was last cleared, so that clearing a
//! table a short search barely used need not look at all of its shards. Not in KataGo, which
//! walks every shard of the node table (`Search::deleteAllTableNodesMulithreaded`) and of the
//! subtree value bias table (`SubtreeValueBiasTable::clearUnusedSynchronous`) for each search:
//! with 65536 shards that walk was about 0.5 ms of a search of one visit on an M5 Mac.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// How many writes a [`FilledShards`] of a search's table remembers. A table written to more
/// often than this is cleared by looking at every shard, as KataGo does, which is then the
/// smaller part of the work. The list is 16 KiB, a 16th of the 65536 shards it stands for;
/// making it longer only moves the point where the full walk takes over.
pub(crate) const FILLED_SHARDS_REMEMBERED: usize = 4096;

/// The indices of the shards written to, up to a fixed number of writes.
#[derive(Debug)]
pub(crate) struct FilledShards {
    /// The shard of each write, in the order of [`Self::note`]; a shard may repeat.
    shards: Box<[AtomicU32]>,
    /// The number of writes, which may pass the length of `shards`.
    writes: AtomicUsize,
}

impl FilledShards {
    /// Remembers up to `remembered` writes.
    pub(crate) fn new(remembered: usize) -> Self {
        Self {
            shards: (0..remembered).map(|_| AtomicU32::new(0)).collect(),
            writes: AtomicUsize::new(0),
        }
    }

    /// Notes a write to shard `shard`. Every write that leaves something in the table must be
    /// noted, from any thread.
    pub(crate) fn note(&self, shard: u32) {
        let slot = self.writes.fetch_add(1, Ordering::Relaxed);
        if let Some(remembered) = self.shards.get(slot) {
            remembered.store(shard, Ordering::Relaxed);
        }
    }

    /// Forgets the writes and returns their shards, or `None` if there were more than are
    /// remembered: then any shard may have been written to.
    pub(crate) fn take(&mut self) -> Option<Vec<u32>> {
        let writes = std::mem::take(self.writes.get_mut());
        let noted = self.shards.get_mut(..writes)?;
        Some(noted.iter_mut().map(|shard| *shard.get_mut()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shards_of_the_writes_are_given_once() {
        let mut filled = FilledShards::new(3);
        assert_eq!(filled.take(), Some(vec![]));
        filled.note(5);
        filled.note(2);
        filled.note(5);
        assert_eq!(filled.take(), Some(vec![5, 2, 5]));
        assert_eq!(filled.take(), Some(vec![]));
    }

    /// One write more than are remembered: the shards are not known, and the count starts
    /// again.
    #[test]
    fn too_many_writes_are_not_known() {
        let mut filled = FilledShards::new(3);
        for shard in 0..4 {
            filled.note(shard);
        }
        assert_eq!(filled.take(), None);
        filled.note(7);
        assert_eq!(filled.take(), Some(vec![7]));
    }
}
