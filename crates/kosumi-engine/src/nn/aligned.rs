//! A buffer of `f32`s aligned to a cache line. KataGo 1.19.0 `cpp/neuralnet/eigenkernels.h`
//! `AlignedBuffer`.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// The bytes of a cache line. KataGo `AlignedBuffer::CACHE_LINE`.
const CACHE_LINE: usize = 64;
/// The bytes of a huge page. KataGo `AlignedBuffer::HUGE_PAGE`.
const HUGE_PAGE: usize = 2 << 20;

/// A slice of `f32`s whose start is aligned to a cache line, so that vector loads of packed
/// weights do not straddle lines. It starts as zeros.
pub(super) struct AlignedBuf {
    start: NonNull<f32>,
    len: usize,
}

// SAFETY: it owns its memory as a `Vec<f32>` does.
unsafe impl Send for AlignedBuf {}
// SAFETY: as above; a shared reference only reads.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    /// How `len` values are laid out: on huge pages when they fill one, on Linux. `None` for
    /// no values, which take no memory.
    fn layout(len: usize) -> Option<Layout> {
        let layout = Layout::array::<f32>(len).expect("a length that fits in memory");
        let huge = cfg!(any(target_os = "linux", target_os = "android"));
        let align = if huge && layout.size() >= HUGE_PAGE {
            HUGE_PAGE
        } else {
            CACHE_LINE
        };
        let layout = layout.align_to(align).expect("a power of two");
        (len > 0).then_some(layout)
    }

    pub(super) fn zeroed(len: usize) -> Self {
        let Some(layout) = Self::layout(len) else {
            return Self {
                start: NonNull::dangling(),
                len,
            };
        };
        // SAFETY: the layout is not empty.
        let start = NonNull::new(unsafe { alloc(layout) }.cast::<f32>())
            .unwrap_or_else(|| handle_alloc_error(layout));
        if layout.align() == HUGE_PAGE {
            // Before the first write, which is when the pages are given.
            advise_huge_pages(start, layout.size());
        }
        // SAFETY: `len` values were just allocated; all bits zero is 0.0.
        unsafe { start.write_bytes(0, len) };
        Self { start, len }
    }

    /// Makes it at least `len` long, for reuse as scratch; the contents are unspecified.
    pub(super) fn grow(&mut self, len: usize) {
        if self.len < len {
            *self = Self::zeroed(len);
        }
    }
}

/// Asks Linux for huge pages: the weights are big and read through once per evaluation, where
/// small pages cost many misses of the address cache. KataGo `AlignedBuffer::AlignedBuffer`.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn advise_huge_pages(start: NonNull<f32>, bytes: usize) {
    use std::ffi::{c_int, c_void};
    /// `MADV_HUGEPAGE` of Linux's `<asm-generic/mman-common.h>`.
    const MADV_HUGEPAGE: c_int = 14;
    unsafe extern "C" {
        /// From the C library, which the standard library links already.
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }
    // SAFETY: whole pages of memory allocated by the caller. It is only a hint, harmless if
    // it fails.
    unsafe {
        madvise(
            start.as_ptr().cast(),
            bytes / HUGE_PAGE * HUGE_PAGE,
            MADV_HUGEPAGE,
        );
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn advise_huge_pages(_: NonNull<f32>, _: usize) {}

impl Default for AlignedBuf {
    fn default() -> Self {
        Self::zeroed(0)
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Some(layout) = Self::layout(self.len) {
            // SAFETY: allocated in `zeroed` with this layout.
            unsafe { dealloc(self.start.as_ptr().cast(), layout) };
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: `start` points to `len` initialized values, or is dangling for none.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in `deref`, and `self` is borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr(), self.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_a_zeroed_aligned_slice_of_the_length_asked() {
        for len in [0, 1, 15, 16, 17, 100, HUGE_PAGE / 4 + 1] {
            let mut buf = AlignedBuf::zeroed(len);
            assert_eq!(buf.len(), len);
            assert!(len == 0 || buf.as_ptr().align_offset(CACHE_LINE) == 0);
            assert!(buf.iter().all(|&v| v == 0.0));
            if let Some(last) = buf.last_mut() {
                *last = 3.0;
                assert_eq!(buf[len - 1], 3.0);
            }
        }
    }

    #[test]
    fn it_grows_only_when_too_short() {
        let mut buf = AlignedBuf::zeroed(4);
        buf.grow(3);
        assert_eq!(buf.len(), 4);
        buf.grow(40);
        assert_eq!(buf.len(), 40);
    }
}
