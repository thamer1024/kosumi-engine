//! Turning a panic of one request into an error, so that an app that embeds the engine gets an
//! answer instead of waiting. KataGo has no counterpart: an exception on its threads ends the
//! program.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Runs `f`, giving the message of its panic as the error. The panic hook has reported the
/// panic by then.
///
/// What `f` was changing may be left half changed: the caller drops it instead of using it again.
pub(crate) fn catch<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|panic| message(&*panic).to_owned())
}

/// The text a panic was raised with.
fn message(panic: &(dyn Any + Send)) -> &str {
    if let Some(s) = panic.downcast_ref::<&str>() {
        s
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s
    } else {
        "no message"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_passes_and_a_panic_gives_its_message() {
        assert_eq!(catch(|| 3), Ok(3));
        let n = 7;
        assert_eq!(catch(|| panic!("plain")), Err::<(), _>("plain".to_owned()));
        assert_eq!(catch(|| panic!("n {n}")), Err::<(), _>("n 7".to_owned()));
        assert_eq!(
            catch(|| std::panic::panic_any(n)),
            Err::<(), _>("no message".to_owned())
        );
    }
}
