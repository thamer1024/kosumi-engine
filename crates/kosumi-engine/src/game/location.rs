//! Writing and reading board locations as GTP text. KataGo 1.19.0 `cpp/game/board.cpp`
//! `Location::toString`, `Location::tryOfString`.

use super::board::Loc;

/// Column letters, without `I`.
const X_CHARS: &[u8; 25] = b"ABCDEFGHJKLMNOPQRSTUVWXYZ";

/// `(x,y)`, `pass` or `null`. KataGo `Location::toStringMach`.
pub fn to_string_mach(loc: Loc, x_size: usize) -> String {
    match loc {
        Loc::PASS => "pass".to_owned(),
        Loc::NULL => "null".to_owned(),
        _ => format!("({},{})", loc.x(x_size), loc.y(x_size)),
    }
}

/// GTP text such as `D4`, `pass` or `null`. KataGo `Location::toString`.
pub fn to_string(loc: Loc, x_size: usize, y_size: usize) -> String {
    if loc == Loc::PASS || loc == Loc::NULL {
        return to_string_mach(loc, x_size);
    }
    let (x, y) = (loc.x(x_size), loc.y(x_size));
    if x < 0 || y < 0 || x as usize >= x_size || y as usize >= y_size {
        return to_string_mach(loc, x_size);
    }
    let (x, row) = (x as usize, y_size - y as usize);
    if x <= 24 {
        format!("{}{row}", char::from(X_CHARS[x]))
    } else {
        format!(
            "{}{}{row}",
            char::from(X_CHARS[x / 25 - 1]),
            char::from(X_CHARS[x % 25])
        )
    }
}

/// KataGo `tryParseLetterCoordinate`.
fn parse_letter(c: u8) -> Option<i32> {
    match c {
        b'A'..=b'H' => Some(i32::from(c - b'A')),
        b'a'..=b'h' => Some(i32::from(c - b'a')),
        b'J'..=b'Z' => Some(i32::from(c - b'A') - 1),
        b'j'..=b'z' => Some(i32::from(c - b'a') - 1),
        _ => None,
    }
}

/// Parses GTP text, `pass`, `pss` or `(x,y)`. KataGo `Location::tryOfString`.
pub fn parse(s: &str, x_size: usize, y_size: usize) -> Option<Loc> {
    let s = crate::config::trim(s);
    if s.len() < 2 {
        return None;
    }
    if s.eq_ignore_ascii_case("pass") || s.eq_ignore_ascii_case("pss") {
        return Some(Loc::PASS);
    }
    let in_range =
        |x: i32, y: i32| x >= 0 && y >= 0 && (x as usize) < x_size && (y as usize) < y_size;
    if let Some(inner) = s.strip_prefix('(') {
        let inner = inner.strip_suffix(')')?;
        let pieces: Vec<&str> = inner.split(',').collect();
        let [px, py] = pieces.as_slice() else {
            return None;
        };
        let x = parse_int(px)?;
        let y = parse_int(py)?;
        return in_range(x, y).then(|| Loc::new(x as usize, y as usize, x_size));
    }
    let bytes = s.as_bytes();
    let mut x = parse_letter(bytes[0])?;
    let rest = if bytes[1].is_ascii_alphabetic() {
        x = (x + 1) * 25 + parse_letter(bytes[1])?;
        &s[2..]
    } else {
        &s[1..]
    };
    let y = y_size as i32 - parse_int(rest)?;
    in_range(x, y).then(|| Loc::new(x as usize, y as usize, x_size))
}

/// KataGo `Global::tryStringToInt`: trimmed, optional sign, all digits.
fn parse_int(s: &str) -> Option<i32> {
    crate::config::trim(s).parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_gtp_text() {
        for (text, x, y) in [("A19", 0, 0), ("T1", 18, 18), ("J10", 8, 9), ("d4", 3, 15)] {
            let loc = parse(text, 19, 19).unwrap();
            assert_eq!(loc, Loc::new(x, y, 19), "{text}");
            assert_eq!(to_string(loc, 19, 19), text.to_ascii_uppercase());
        }
        assert_eq!(parse("PASS", 9, 9), Some(Loc::PASS));
        assert_eq!(parse("I5", 9, 9), None);
        assert_eq!(parse("K5", 9, 9), None);
        assert_eq!(parse("A10", 9, 9), None);
        assert_eq!(parse("(2,3)", 9, 9), Some(Loc::new(2, 3, 9)));
        assert_eq!(to_string(Loc::NULL, 9, 9), "null");
    }

    /// KataGo 1.19.0 `cpp/tests/testboardbasic.cpp`.
    #[test]
    fn x_y_coordinates_must_be_on_the_board() {
        assert_eq!(parse("(0,0)", 19, 19), Some(Loc::new(0, 0, 19)));
        assert_eq!(parse("(18,18)", 19, 19), Some(Loc::new(18, 18, 19)));
        assert_eq!(parse("(12,4)", 13, 9), Some(Loc::new(12, 4, 13)));
        for (s, x, y) in [
            ("(19,0)", 19, 19),
            ("(0,19)", 19, 19),
            ("(-1,0)", 19, 19),
            ("(0,-1)", 19, 19),
            ("(13,0)", 13, 9),
            ("(0,9)", 13, 9),
            ("(5000,5000)", 19, 19),
        ] {
            assert_eq!(parse(s, x, y), None, "{s}");
        }
    }
}
