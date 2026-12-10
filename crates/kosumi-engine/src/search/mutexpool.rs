//! A pool of mutexes shared by many objects. KataGo 1.18.1 `cpp/search/mutexpool.h` and
//! `mutexpool.cpp`.

use std::sync::Mutex;

use crate::core::hash::Hash128;

/// KataGo `MutexPool`.
#[derive(Debug)]
pub(crate) struct MutexPool {
    mutexes: Box<[Mutex<()>]>,
}

impl MutexPool {
    /// KataGo `MutexPool::MutexPool`.
    pub(crate) fn new(n: u32) -> Self {
        Self {
            mutexes: (0..n).map(|_| Mutex::new(())).collect(),
        }
    }

    /// KataGo `MutexPool::getNumMutexes`.
    pub(crate) fn get_num_mutexes(&self) -> u32 {
        u32::try_from(self.mutexes.len()).expect("built from a u32")
    }

    /// KataGo `MutexPool::getMutex`.
    pub(crate) fn get_mutex(&self, idx: u32) -> &Mutex<()> {
        &self.mutexes[idx as usize]
    }

    /// KataGo `MutexPool::getMutexWithModulo(uint64_t)` (and the `uint32_t` one).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "part of KataGo's MutexPool, unused by its search")
    )]
    pub(crate) fn get_mutex_with_modulo(&self, idx: u64) -> &Mutex<()> {
        &self.mutexes[usize::try_from(idx % self.mutexes.len() as u64).expect("below the length")]
    }

    /// KataGo `MutexPool::getMutexWithModulo(Hash128)`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "part of KataGo's MutexPool, unused by its search")
    )]
    pub(crate) fn get_mutex_with_modulo_hash(&self, hash: Hash128) -> &Mutex<()> {
        self.get_mutex_with_modulo(hash.hash0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modulo_wraps_around_the_pool() {
        let pool = MutexPool::new(4);
        assert_eq!(pool.get_num_mutexes(), 4);
        assert!(std::ptr::eq(
            pool.get_mutex_with_modulo(6),
            pool.get_mutex(2)
        ));
        assert!(std::ptr::eq(
            pool.get_mutex_with_modulo_hash(Hash128::new(5, 0)),
            pool.get_mutex(1)
        ));
    }
}
