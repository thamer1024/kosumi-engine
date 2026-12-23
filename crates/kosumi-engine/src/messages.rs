//! Messages that KataGo writes to standard error or its log, kept here for the caller instead:
//! the library never writes to standard output, standard error or a log file, since it runs
//! inside an app that owns them. Those that come while an engine starts are returned in
//! [`crate::StartInfo::messages`]; later ones wait for [`take_messages`]. The `kosumi-engine`
//! program writes them all to standard error, where KataGo writes them (DIFFERENCES.md).

use std::collections::VecDeque;
#[cfg(any(feature = "opencl", test))]
use std::io::{self, Write};
use std::sync::{Mutex, PoisonError};

#[cfg(any(feature = "opencl", test))]
use crate::nn::backend::LogSink;

/// At most this many messages wait; older ones are dropped first, so that a caller that never
/// takes them does not grow memory.
const MAX_WAITING: usize = 1000;

static WAITING: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

/// Keeps one line for the caller.
pub(crate) fn note(line: impl Into<String>) {
    let mut waiting = WAITING.lock().unwrap_or_else(PoisonError::into_inner);
    if waiting.len() == MAX_WAITING {
        waiting.pop_front();
    }
    waiting.push_back(line.into());
}

/// Takes the messages that have come since the last call, oldest first: the OpenCL tuner's
/// progress, warnings from TensorRT, and the reports asked for by the `KOSUMI_*_PROFILE`
/// environment variables. They are shared by every engine in the process. At most 1000 wait;
/// older ones are dropped.
#[must_use]
pub fn take_messages() -> Vec<String> {
    let mut waiting = WAITING.lock().unwrap_or_else(PoisonError::into_inner);
    waiting.drain(..).collect()
}

/// A writer that gives its lines to a backend's log, for code that writes to a stream as KataGo's does.
/// A last line without its end is kept when the writer is dropped.
#[cfg(any(feature = "opencl", test))]
pub(crate) struct LineWriter {
    log: LogSink,
    pending: Vec<u8>,
}

#[cfg(any(feature = "opencl", test))]
impl LineWriter {
    /// A writer to `log`.
    pub(crate) fn new(log: LogSink) -> Self {
        Self {
            log,
            pending: Vec::new(),
        }
    }
}

#[cfg(any(feature = "opencl", test))]
impl Write for LineWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(buf);
        while let Some(end) = self.pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).collect();
            (self.log)(String::from_utf8_lossy(&line[..end]).trim_end_matches('\r'));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(any(feature = "opencl", test))]
impl Drop for LineWriter {
    fn drop(&mut self) {
        if !self.pending.is_empty() {
            (self.log)(&String::from_utf8_lossy(&self.pending));
        }
    }
}

/// The TensorRT shim's logger and notices (`nn/trt/shim.cpp`). It must not unwind into C++,
/// and does not: `note` only locks and pushes.
#[cfg(feature = "tensorrt")]
pub(crate) extern "C" fn note_from_c(line: *const std::ffi::c_char) {
    if line.is_null() {
        return;
    }
    // SAFETY: the shim passes a NUL-terminated string that lives for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(line) };
    note(text.to_string_lossy());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test, since the messages are shared by the process.
    #[test]
    fn lines_wait_in_order_and_the_oldest_go_first() {
        let _ = take_messages();
        {
            let mut w = LineWriter::new(std::sync::Arc::new(|line| note(line)));
            write!(w, "a\r\nb").unwrap();
            writeln!(w, "c").unwrap();
            write!(w, "d").unwrap();
        }
        assert_eq!(take_messages(), ["a", "bc", "d"]);
        assert!(take_messages().is_empty());
        for i in 0..MAX_WAITING + 5 {
            note(i.to_string());
        }
        let all = take_messages();
        assert_eq!(all.len(), MAX_WAITING);
        assert_eq!(all[0], "5");
    }
}
