//! Reading arrays of numbers from JSON as KataGo 1.19.0 `cpp/command/analysis.cpp` does.

use serde_json::Value;

/// 2^63, exact as a double: the first value above every `i64`.
const I64_END: f64 = 9_223_372_036_854_775_808.0;

/// An array of integers, each also taken as a float of whole value such as `1.0`, as some JSON
/// libraries write them. `None` if any element is not one or does not fit. KataGo
/// `tryParseIntegerArray`.
pub(crate) fn integer_array(value: &Value) -> Option<Vec<i64>> {
    value.as_array()?.iter().map(whole_number).collect()
}

/// An array of integers that fit a C++ `int`. KataGo `tryParseIntArray`.
pub(crate) fn int_array(value: &Value) -> Option<Vec<i32>> {
    integer_array(value)?
        .into_iter()
        .map(|x| i32::try_from(x).ok())
        .collect()
}

fn whole_number(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    if number.is_f64() {
        let x = number.as_f64()?;
        (x == x.floor() && (-I64_END..I64_END).contains(&x)).then_some(x as i64)
    } else {
        number.as_i64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Option<Vec<i64>> {
        integer_array(&serde_json::from_str(text).unwrap())
    }

    #[test]
    fn whole_numbers_are_integers() {
        assert_eq!(read("[]"), Some(vec![]));
        assert_eq!(read("[1,-2,3.0,-0.0,1e3]"), Some(vec![1, -2, 3, 0, 1000]));
        assert_eq!(
            read("[9223372036854775807,-9223372036854775808,-9223372036854775808.0]"),
            Some(vec![i64::MAX, i64::MIN, i64::MIN])
        );
        for bad in [
            "1",
            "null",
            "[1.5]",
            "[true]",
            "[\"1\"]",
            "[null]",
            "[[1]]",
            "[9223372036854775808]",
            "[9223372036854775808.0]",
            "[1e300]",
        ] {
            assert_eq!(read(bad), None, "{bad}");
        }
    }

    #[test]
    fn an_int_array_keeps_to_32_bits() {
        let read = |text: &str| int_array(&serde_json::from_str(text).unwrap());
        assert_eq!(
            read("[2147483647,-2147483648]"),
            Some(vec![i32::MAX, i32::MIN])
        );
        assert_eq!(read("[2147483648]"), None);
        assert_eq!(read("[-2147483649.0]"), None);
    }
}
