//! Writing JSON the way KataGo's JSON library (nlohmann::json 3.x `dump()`) writes it.
//!
//! Keys come out sorted (as `serde_json::Map` without `preserve_order` already does), with no
//! spaces, non-ASCII text as is, and floating-point numbers in nlohmann's layout (`1e+30`,
//! `1e-05`, `100.0`). The digits are the shortest that read back to the same `f64`, which is
//! what nlohmann's Grisu2 gives in nearly every case.

use std::io;

use serde::Serialize;
use serde_json::Value;
use serde_json::ser::{Formatter, Serializer};

/// Serializes a JSON value as one line, byte for byte as KataGo's analysis engine prints it.
pub fn to_katago_json(value: &Value) -> String {
    let mut out = Vec::new();
    let mut serializer = Serializer::with_formatter(&mut out, NlohmannFormatter);
    value
        .serialize(&mut serializer)
        .expect("serializing a serde_json::Value into a Vec cannot fail");
    String::from_utf8(out).expect("serde_json writes UTF-8")
}

/// A compact formatter whose floats follow nlohmann::json.
struct NlohmannFormatter;

impl Formatter for NlohmannFormatter {
    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        writer.write_all(format_f64(value).as_bytes())
    }

    fn write_f32<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f32) -> io::Result<()> {
        self.write_f64(writer, f64::from(value))
    }
}

/// Largest position of the decimal point printed without an exponent:
/// `std::numeric_limits<double>::digits10`.
const MAX_EXP: i32 = 15;
/// Smallest position of the decimal point, exclusive, printed without an exponent.
const MIN_EXP: i32 = -4;

/// Formats a float as nlohmann::json 3.x `dtoa_impl::format_buffer` lays it out.
///
/// `n` is the position of the decimal point relative to the start of the digits.
fn format_f64(value: f64) -> String {
    if !value.is_finite() {
        // nlohmann::json dumps NaN and infinities as null.
        return "null".to_owned();
    }
    let sci = format!("{:e}", value.abs());
    let (mantissa, exponent) = sci
        .split_once('e')
        .expect("`{:e}` always writes an exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().expect("`{:e}` writes an integer exponent");
    let k = i32::try_from(digits.len()).expect("an f64 has at most 17 significant digits");
    let n = exponent + 1;

    let sign = if value.is_sign_negative() { "-" } else { "" };
    let body = if k <= n && n <= MAX_EXP {
        format!("{digits}{}.0", "0".repeat(usize_from(n - k)))
    } else if 0 < n && n <= MAX_EXP {
        let (int_part, frac_part) = digits.split_at(usize_from(n));
        format!("{int_part}.{frac_part}")
    } else if MIN_EXP < n && n <= 0 {
        format!("0.{}{digits}", "0".repeat(usize_from(-n)))
    } else {
        let (first, rest) = digits.split_at(1);
        let point = if rest.is_empty() { "" } else { "." };
        let exp = n - 1;
        let exp_sign = if exp < 0 { '-' } else { '+' };
        format!("{first}{point}{rest}e{exp_sign}{:02}", exp.abs())
    };
    format!("{sign}{body}")
}

fn usize_from(x: i32) -> usize {
    usize::try_from(x).expect("checked to be non-negative")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn floats_follow_nlohmann_layout() {
        let cases = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (100.0, "100.0"),
            (0.1, "0.1"),
            (-1.5, "-1.5"),
            (123.456, "123.456"),
            (0.001, "0.001"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.25e-7, "1.25e-07"),
            (1e14, "100000000000000.0"),
            (1e15, "1e+15"),
            (1e16, "1e+16"),
            (1e30, "1e+30"),
            (1.5e300, "1.5e+300"),
            (2.5e-300, "2.5e-300"),
            (0.4867510795593262, "0.4867510795593262"),
            (f64::NAN, "null"),
        ];
        for (value, expected) in cases {
            assert_eq!(format_f64(value), expected, "{value:e}");
        }
    }

    #[test]
    fn objects_are_sorted_and_compact() {
        let value = json!({"z": "é\u{1}", "a": [1, -2, 0.5, true, null], "m": {"y": 1e30}});
        assert_eq!(
            to_katago_json(&value),
            r#"{"a":[1,-2,0.5,true,null],"m":{"y":1e+30},"z":"é\u0001"}"#
        );
    }
}
