//! Reading KataGo `.cfg` files.
//!
//! Same format and override rules as KataGo 1.19.0 `cpp/core/config_parser.cpp` `ConfigParser`,
//! so that one config file works with both this engine and KataGo. Keys this engine does not
//! use are kept and ignored, never rejected.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, PoisonError};

/// An error while reading a config file or applying overrides.
#[derive(Debug)]
pub enum ConfigError {
    /// A config file could not be read.
    Io {
        /// The path as it was opened.
        path: String,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The text is not a valid config. The message is the same as KataGo's.
    Parse(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "Could not open file {path}: {source}"),
            Self::Parse(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Parse(_) => None,
        }
    }
}

/// Reads an integer as C++ `istringstream >> int64_t` with nothing left over does, after
/// trimming: an optional sign and decimal digits, failing on overflow.
/// KataGo `Global::tryStringToInt64`.
fn parse_cpp_integer(s: &str) -> Option<i64> {
    let s = trim(s);
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.strip_prefix('+').unwrap_or(s).parse().ok()
}

/// Reads a number as C++ `istringstream >> double` with nothing left over does, after trimming:
/// an optional sign, decimal digits with an optional point, and an optional exponent. Out of
/// range values fail, as the stream sets its fail bit. KataGo `Global::tryStringToDouble`.
fn parse_cpp_double(s: &str) -> Option<f64> {
    let s = trim(s);
    is_cpp_decimal(s)
        .then(|| s.parse::<f64>().ok())
        .flatten()
        .filter(|x| x.is_finite())
}

/// As [`parse_cpp_double`], for `float`. KataGo `Global::tryStringToFloat`.
fn parse_cpp_float(s: &str) -> Option<f32> {
    let s = trim(s);
    is_cpp_decimal(s)
        .then(|| s.parse::<f32>().ok())
        .flatten()
        .filter(|x| x.is_finite())
}

/// Whether `s` is a decimal number with no `inf`, `nan` or hexadecimal forms.
fn is_cpp_decimal(s: &str) -> bool {
    let body = s.strip_prefix(['+', '-']).unwrap_or(s);
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(i) => (&body[..i], Some(&body[i + 1..])),
        None => (body, None),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit());
    let mantissa_ok =
        digits(int_part) && digits(frac_part) && !(int_part.is_empty() && frac_part.is_empty());
    let exponent_ok = exponent.is_none_or(|e| {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        !e.is_empty() && digits(e)
    });
    mantissa_ok && exponent_ok
}

/// Formats a number as C++ `ostream << double` does with the default precision 6 (`%g`).
/// KataGo `Global::doubleToString` and `Global::floatToString`.
pub(crate) fn cpp_g6(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".to_owned()
        } else if x > 0.0 {
            "inf".to_owned()
        } else {
            "-inf".to_owned()
        };
    }
    let sci = format!("{x:.5e}");
    let (mantissa, exponent) = sci.split_once('e').expect("`{:e}` writes an exponent");
    let exponent: i32 = exponent.parse().expect("`{:e}` writes an integer exponent");
    let strip = |t: String| {
        if t.contains('.') {
            t.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            t
        }
    };
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).expect("exponent below 6");
        strip(format!("{x:.decimals$}"))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa.to_owned()), exponent.abs())
    }
}

/// Keys that exclude each other when given as overrides: giving one side removes the other.
///
/// KataGo 1.19.0 `cpp/program/setup.cpp` `Setup::getMutexKeySets`.
const MUTEX_KEY_SETS: &[(&[&str], &[&str])] = &[
    (
        &["rules"],
        &[
            "koRule",
            "scoringRule",
            "multiStoneSuicideLegal",
            "taxRule",
            "hasButton",
            "whiteBonusPerHandicapStone",
            "friendlyPassOk",
            "whiteHandicapBonus",
        ],
    ),
    // The analysis engine's alias of the first.
    (
        &["numSearchThreads"],
        &["numSearchThreadsPerAnalysisThread"],
    ),
    // The second is the older form of the first.
    (&["whiteHandicapBonus"], &["whiteBonusPerHandicapStone"]),
];

/// The key-value pairs of a KataGo config, after includes and overrides, and the keys
/// read so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Config {
    file_name: String,
    overrides_applied: bool,
    key_values: BTreeMap<String, String>,
    used_keys: UsedKeys,
}

/// The keys whose values were read. KataGo `ConfigParser::usedKeys`, which reads mark through
/// a shared reference, as here.
#[derive(Debug, Default)]
struct UsedKeys(Mutex<BTreeSet<String>>);

impl UsedKeys {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeSet<String>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Clone for UsedKeys {
    fn clone(&self) -> Self {
        Self(Mutex::new(self.lock().clone()))
    }
}

impl PartialEq for UsedKeys {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other) || *self.lock() == *other.lock()
    }
}

impl Eq for UsedKeys {}

impl Config {
    /// Reads a config file, following `@include` lines.
    ///
    /// KataGo 1.19.0 `ConfigParser::initialize(const string&)`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let file_name = path.as_ref().to_string_lossy().into_owned();
        let mut reader = Reader::default();
        reader.read_file(&file_name, &file_name)?;
        Ok(Self {
            file_name,
            overrides_applied: false,
            key_values: reader.key_values,
            used_keys: UsedKeys::default(),
        })
    }

    /// Parses config text that has no file. `@include` paths are relative to the current
    /// directory.
    ///
    /// KataGo 1.19.0 `ConfigParser::initialize(istream&)`.
    pub fn parse_str(text: &str) -> Result<Self, ConfigError> {
        let mut reader = Reader::default();
        reader.read_content(text)?;
        Ok(Self {
            file_name: String::new(),
            overrides_applied: false,
            key_values: reader.key_values,
            used_keys: UsedKeys::default(),
        })
    }

    /// Reads another config file whose keys replace the keys read so far, as KataGo does for
    /// a second `-config` argument. A key it sets also removes those that it excludes.
    ///
    /// KataGo 1.19.0 `ConfigParser::overrideKeys(const string&, const vector& mutexKeySets)`.
    pub fn override_from_file(&mut self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        self.override_with(Self::from_file(path)?);
        Ok(())
    }

    /// Lets the keys of `other`, read from a file, replace the keys read so far, as
    /// [`Self::override_from_file`] does.
    pub(crate) fn override_with(&mut self, other: Self) {
        self.erase_mutex_key_conflicts(&other.key_values);
        self.key_values.extend(other.key_values);
    }

    /// Applies a `-override-config` argument such as `"maxVisits=10, rules=japanese"`.
    ///
    /// An empty value removes the key. Giving `rules` removes the detailed rule keys and the
    /// other way around. KataGo 1.19.0 `KataGoCommandLine::maybeApplyOverrideConfigArg`.
    pub fn apply_override_arg(&mut self, comma_separated: &str) -> Result<(), ConfigError> {
        if comma_separated.is_empty() {
            return Ok(());
        }
        let new_key_values = parse_comma_separated(comma_separated)?;
        self.apply_overrides(&new_key_values);
        Ok(())
    }

    /// Applies key-value overrides with the mutually exclusive rule keys.
    ///
    /// KataGo 1.19.0 `ConfigParser::overrideKeys(const map&, const vector& mutexKeySets)`.
    pub fn apply_overrides(&mut self, new_key_values: &BTreeMap<String, String>) {
        self.erase_mutex_key_conflicts(new_key_values);
        for (key, value) in new_key_values {
            if value.is_empty() {
                self.key_values.remove(key);
            } else {
                self.key_values.insert(key.clone(), value.clone());
            }
        }
        self.overrides_applied = true;
    }

    /// Removes the keys that those set to a value in `new_key_values` exclude. An empty value
    /// deletes its key, which excludes nothing. KataGo 1.19.0
    /// `ConfigParser::eraseMutexKeyConflicts`.
    fn erase_mutex_key_conflicts(&mut self, new_key_values: &BTreeMap<String, String>) {
        let sets_any_of = |keys: &[&str]| {
            keys.iter()
                .any(|k| new_key_values.get(*k).is_some_and(|v| !v.is_empty()))
        };
        for (a, b) in MUTEX_KEY_SETS {
            for (keys, excluded) in [(a, b), (b, a)] {
                if sets_any_of(keys) {
                    self.key_values
                        .retain(|k, _| !excluded.contains(&k.as_str()));
                }
            }
        }
    }

    /// Renames a key, failing when both names are present.
    ///
    /// KataGo 1.19.0 `ConfigParser::applyAlias`.
    pub fn apply_alias(
        &mut self,
        map_this_key: &str,
        to_this_key: &str,
    ) -> Result<(), ConfigError> {
        if self.contains(map_this_key) && self.contains(to_this_key) {
            return Err(ConfigError::Parse(format!(
                "Cannot specify both {map_this_key} and {to_this_key} in the same config"
            )));
        }
        if let Some(value) = self.key_values.remove(map_this_key) {
            self.key_values.insert(to_this_key.to_owned(), value);
            let mut used = self.used_keys.lock();
            if used.remove(map_this_key) {
                used.insert(to_this_key.to_owned());
            }
        }
        Ok(())
    }

    /// Sets a key to a value given by the program rather than a config, leaving the file
    /// name as it is (unlike [`Self::apply_overrides`], whose note KataGo's messages show).
    pub(crate) fn set(&mut self, key: &str, value: &str) {
        self.key_values.insert(key.to_owned(), value.to_owned());
    }

    /// The file name, with KataGo's note appended when overrides were applied.
    pub fn file_name(&self) -> String {
        let note = if self.overrides_applied {
            " and/or command-line and query overrides"
        } else {
            ""
        };
        format!("{}{note}", self.file_name)
    }

    /// Where the values are from, to end an error message with. KataGo 1.19.0
    /// `ConfigParser::sourceDescription`.
    fn source_description(&self) -> String {
        if !self.file_name.is_empty() {
            format!(" in config file {}", self.file_name())
        } else if self.overrides_applied {
            " in command-line and query overrides".to_owned()
        } else {
            String::new()
        }
    }

    /// Whether the key is present.
    pub fn contains(&self, key: &str) -> bool {
        self.key_values.contains_key(key)
    }

    /// The raw value of a key, which marks it as used.
    pub fn get(&self, key: &str) -> Option<&str> {
        let value = self.key_values.get(key).map(String::as_str);
        if value.is_some() {
            self.used_keys.lock().insert(key.to_owned());
        }
        value
    }

    /// Marks every key present as used. KataGo `ConfigParser::markAllKeysUsedWithPrefix("")`.
    pub fn mark_all_keys_used(&self) {
        self.used_keys
            .lock()
            .extend(self.key_values.keys().cloned());
    }

    /// Makes a key count as not read yet. KataGo 1.19.0 `ConfigParser::unsetUsedKey`.
    pub(crate) fn unset_used_key(&self, key: &str) {
        self.used_keys.lock().remove(key);
    }

    /// The keys present but never read, sorted. KataGo `ConfigParser::unusedKeys`.
    pub fn unused_keys(&self) -> Vec<String> {
        let used = self.used_keys.lock();
        self.key_values
            .keys()
            .filter(|k| !used.contains(*k))
            .cloned()
            .collect()
    }

    /// The value as a bool, `true` or `false` ignoring case. KataGo `ConfigParser::getBool`.
    ///
    /// # Errors
    ///
    /// The key is missing or the value is not a bool, with KataGo's message.
    pub fn get_bool(&self, key: &str) -> Result<bool, ConfigError> {
        let value = self.get_string(key)?;
        match trim(value).to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(ConfigError::Parse(format!(
                "Could not parse '{value}' as bool for key '{key}'{}",
                self.source_description()
            ))),
        }
    }

    /// The value as KataGo's `enabled_t`: `Some(true)`, `Some(false)` or `None` for `auto`.
    /// KataGo `ConfigParser::getEnabled` and `enabled_t::tryParse`.
    ///
    /// # Errors
    ///
    /// The key is missing or the value is not a bool or `auto`, with KataGo's message.
    pub fn get_enabled(&self, key: &str) -> Result<Option<bool>, ConfigError> {
        let value = trim(self.get_string(key)?).to_ascii_lowercase();
        match value.as_str() {
            "1" | "t" | "true" | "enabled" | "y" | "yes" => Ok(Some(true)),
            "0" | "f" | "false" | "disabled" | "n" | "no" => Ok(Some(false)),
            "auto" => Ok(None),
            _ => Err(ConfigError::Parse(format!(
                "Could not parse '{value}' as bool or auto for key '{key}'{}",
                self.source_description()
            ))),
        }
    }

    /// The value as an `int` from `min` to `max`. KataGo `ConfigParser::getInt`.
    ///
    /// # Errors
    ///
    /// The key is missing, or the value is not an int or is out of range, with KataGo's message.
    pub fn get_int(&self, key: &str, min: i32, max: i32) -> Result<i32, ConfigError> {
        let x = self.get_integer(key, i64::from(min), i64::from(max), "int")?;
        Ok(i32::try_from(x).expect("checked against an i32 range"))
    }

    /// The value as an `int64_t` from `min` to `max`. KataGo `ConfigParser::getInt64`.
    ///
    /// # Errors
    ///
    /// The key is missing, or the value is not an integer or is out of range, with KataGo's
    /// message.
    pub fn get_int64(&self, key: &str, min: i64, max: i64) -> Result<i64, ConfigError> {
        self.get_integer(key, min, max, "int64_t")
    }

    /// The value as a `double` from `min` to `max`. KataGo `ConfigParser::getDouble`.
    ///
    /// # Errors
    ///
    /// The key is missing, or the value is not a number or is out of range, with KataGo's
    /// message.
    pub fn get_double(&self, key: &str, min: f64, max: f64) -> Result<f64, ConfigError> {
        let value = self.get_string(key)?;
        let x = parse_cpp_double(value).ok_or_else(|| {
            ConfigError::Parse(format!(
                "Could not parse '{value}' as double for key '{key}'{}",
                self.source_description()
            ))
        })?;
        self.check_range(key, x, min, max)?;
        Ok(x)
    }

    /// The value as a `float` from `min` to `max`. KataGo `ConfigParser::getFloat`.
    ///
    /// # Errors
    ///
    /// The key is missing, or the value is not a number or is out of range, with KataGo's
    /// message.
    pub fn get_float(&self, key: &str, min: f32, max: f32) -> Result<f32, ConfigError> {
        let value = self.get_string(key)?;
        let x = parse_cpp_float(value).ok_or_else(|| {
            ConfigError::Parse(format!(
                "Could not parse '{value}' as float for key '{key}'{}",
                self.source_description()
            ))
        })?;
        self.check_range(key, f64::from(x), f64::from(min), f64::from(max))?;
        Ok(x)
    }

    /// The value as a string. KataGo `ConfigParser::getString`.
    ///
    /// # Errors
    ///
    /// The key is missing, with KataGo's message.
    pub fn get_str(&self, key: &str) -> Result<&str, ConfigError> {
        self.get_string(key)
    }

    fn check_range(&self, key: &str, x: f64, min: f64, max: f64) -> Result<(), ConfigError> {
        assert!(min <= max, "empty range");
        if x < min || x > max {
            return Err(ConfigError::Parse(format!(
                "Key '{key}' must be in the range {} to {}{}",
                cpp_g6(min),
                cpp_g6(max),
                self.source_description()
            )));
        }
        Ok(())
    }

    /// `kind` is `int` for a C++ `int`, which fails to parse outside the `i32` range.
    fn get_integer(&self, key: &str, min: i64, max: i64, kind: &str) -> Result<i64, ConfigError> {
        assert!(min <= max, "empty range");
        let value = self.get_string(key)?;
        let parsed =
            parse_cpp_integer(value).filter(|x| kind != "int" || i32::try_from(*x).is_ok());
        let x = parsed.ok_or_else(|| {
            ConfigError::Parse(format!(
                "Could not parse '{value}' as {kind} for key '{key}'{}",
                self.source_description()
            ))
        })?;
        if x < min || x > max {
            return Err(ConfigError::Parse(format!(
                "Key '{key}' must be in the range {min} to {max}{}",
                self.source_description()
            )));
        }
        Ok(x)
    }

    /// KataGo `ConfigParser::getString`.
    fn get_string(&self, key: &str) -> Result<&str, ConfigError> {
        self.get(key).ok_or_else(|| {
            ConfigError::Parse(format!(
                "Could not find key '{key}'{}",
                self.source_description()
            ))
        })
    }

    /// All key-value pairs, sorted by key.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.key_values
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
    }
}

/// Parses `key=value, key=value`. A value that starts with a double quote ends at the next one
/// and may hold commas, with the escapes of [`parse_quoted`].
///
/// KataGo 1.19.0 `ConfigParser::parseCommaSeparated`.
pub fn parse_comma_separated(text: &str) -> Result<BTreeMap<String, String>, ConfigError> {
    let fail = |problem: &str, s: &str| {
        Err(ConfigError::Parse(format!(
            "Could not parse kv pair, {problem}:{s}"
        )))
    };
    let mut key_values = BTreeMap::new();
    let mut rest = text;
    while !rest.is_empty() {
        let item = rest;
        let separator = item.find(['=', ',']).unwrap_or(item.len());
        let key = trim(&item[..separator]);
        if !item[separator..].starts_with('=') {
            if !key.is_empty() {
                return fail("could not find '=' in", key);
            }
            rest = item.get(separator + 1..).unwrap_or_default();
            continue;
        }
        let after_equals = item[separator + 1..].trim_start_matches(WHITESPACE);
        let (value, after_value) = if let Some(inside) = after_equals.strip_prefix('"') {
            let Some((value, end)) = parse_quoted(inside) else {
                return fail("missing closing double quote in", item);
            };
            let after = inside[end..].trim_start_matches(WHITESPACE);
            if !after.is_empty() && !after.starts_with(',') {
                return fail(
                    "unexpected characters after closing double quote in",
                    after_equals,
                );
            }
            (value, after)
        } else {
            let end = after_equals.find(',').unwrap_or(after_equals.len());
            let (value, after) = after_equals.split_at(end);
            (trim(value).to_owned(), after)
        };
        key_values.insert(key.to_owned(), value);
        rest = after_value.strip_prefix(',').unwrap_or_default();
    }
    Ok(key_values)
}

/// The whitespace that KataGo trims. KataGo 1.19.0 `cpp/core/global.h` `Global::trim`.
const WHITESPACE: &[char] = &[' ', '\t', '\r', '\n', '\u{0b}', '\u{0c}'];

/// KataGo 1.19.0 `Global::trim` with the default delimiters.
pub(crate) fn trim(s: &str) -> &str {
    s.trim_matches(WHITESPACE)
}

fn is_whitespace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
}

fn read_file(path: &str) -> Result<String, ConfigError> {
    let bytes = std::fs::read(path).map_err(|source| ConfigError::Io {
        path: path.to_owned(),
        source,
    })?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// The directory part of a path including the last slash.
///
/// KataGo 1.19.0 `ConfigParser::extractBaseDir`.
fn extract_base_dir(fname: &str) -> Option<&str> {
    fname.rfind(['/', '\\']).map(|slash| &fname[..=slash])
}

/// Whether the path starts at a root or a drive. KataGo 1.19.0 `FileUtils::isAbsolutePath`.
fn is_absolute_path(path: &str) -> bool {
    matches!(
        Path::new(path).components().next(),
        Some(Component::Prefix(_) | Component::RootDir)
    )
}

/// The state of one read of a config and its includes.
#[derive(Default)]
struct Reader {
    key_values: BTreeMap<String, String>,
    /// The file being read and those that include it, without links and `..`.
    open_files: Vec<PathBuf>,
    /// The directory of the file being read, with its last slash.
    base_dir: String,
    cur_filename: String,
    cur_line_num: usize,
}

impl Reader {
    fn line_and_file_info(&self) -> String {
        format!(", line {} in '{}'", self.cur_line_num, self.cur_filename)
    }

    fn parse_error(&self, message: &str) -> ConfigError {
        ConfigError::Parse(format!("{message}{}", self.line_and_file_info()))
    }

    /// Reads the file at `path`, called `name` in messages, then goes back to the file that
    /// includes it, if any. KataGo 1.19.0 `ConfigParser::processIncludedFile`.
    fn read_file(&mut self, name: &str, path: &str) -> Result<(), ConfigError> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path));
        if self.open_files.contains(&canonical) {
            return Err(self.parse_error(&format!("Circular inclusion of config file '{name}'")));
        }
        self.open_files.push(canonical);
        let base_dir = extract_base_dir(path).unwrap_or_default().to_owned();
        let outer_dir = std::mem::replace(&mut self.base_dir, base_dir);
        let outer_name = std::mem::replace(&mut self.cur_filename, name.to_owned());
        self.read_content(&read_file(path)?)?;
        self.cur_filename = outer_name;
        self.base_dir = outer_dir;
        self.open_files.pop();
        Ok(())
    }

    /// Reads an included file, whose path is relative to the file that includes it or absolute.
    fn include(&mut self, name: &str) -> Result<(), ConfigError> {
        let path = if is_absolute_path(name) {
            name.to_owned()
        } else {
            format!("{}{name}", self.base_dir)
        };
        self.read_file(name, &path)
    }

    /// KataGo 1.19.0 `ConfigParser::readStreamContent`.
    fn read_content(&mut self, text: &str) -> Result<(), ConfigError> {
        self.cur_line_num = 0;
        let mut cur_file_keys = BTreeSet::new();
        for raw_line in text.lines() {
            self.cur_line_num += 1;
            let line = trim(raw_line);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('@') {
                let line_num = self.cur_line_num;
                let fname = self.parse_directive(line)?;
                self.include(&fname)?;
                self.cur_line_num = line_num;
                continue;
            }
            let Some((key, value)) = self.parse_key_value(line)? else {
                continue;
            };
            if cur_file_keys.contains(&key) {
                // KataGo's default for the analysis command: keysOverride = false.
                return Err(ConfigError::Parse(format!(
                    "Key '{key}' was specified multiple times in {}, you probably didn't mean to do this, please delete one of them",
                    self.cur_filename
                )));
            }
            // KataGo's default: keysOverrideFromIncludes = true, so later values win.
            cur_file_keys.insert(key.clone());
            self.key_values.insert(key, value);
        }
        Ok(())
    }

    /// Parses an `@include` line and returns the file name.
    fn parse_directive(&self, line: &str) -> Result<String, ConfigError> {
        let line = line.find('#').map_or(line, |pos| &line[..pos]);
        if line.len() < 9 {
            return Err(self.parse_error("Unsupported @ directive"));
        }
        let separators: &[char] = &[' ', '\t', '\u{0b}', '\u{0c}', '='];
        let Some(pos0) = line.find(separators) else {
            return Err(
                self.parse_error("@ directive without value (key-val separator is not found)")
            );
        };
        let key = trim(&line[..pos0]);
        if key != "@include" {
            return Err(self.parse_error(&format!("Unsupported @ directive '{key}'")));
        }
        let value = &line[pos0 + 1..];
        let Some(pos1) = value.find(|c: char| !separators.contains(&c)) else {
            return Err(self.parse_error(
                "@ directive without value (value after key-val separator is not found)",
            ));
        };
        let value = trim(&value[pos1..]).trim_matches('\'').trim_matches('"');
        Ok(value.to_owned())
    }

    /// Parses one trimmed line that is not a directive. Returns `None` for a comment.
    ///
    /// KataGo 1.19.0 `ConfigParser::parseKeyValue`.
    fn parse_key_value(&self, line: &str) -> Result<Option<(String, String)>, ConfigError> {
        let bad = || self.parse_error("Could not parse key value pair");
        let bytes = line.as_bytes();
        let mut i = 0;

        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' {
                i += 1;
            } else if c == b'#' {
                return if i > 0 { Err(bad()) } else { Ok(None) };
            } else if is_whitespace(c) || c == b'=' {
                break;
            } else {
                return Err(bad());
            }
        }
        let key = &line[..i];
        let found_any_key = !key.is_empty();

        while i < bytes.len() && bytes[i] != b'=' {
            match bytes[i] {
                c if is_whitespace(c) => i += 1,
                b'#' if found_any_key => return Err(bad()),
                b'#' => return Ok(None),
                _ => return Err(bad()),
            }
        }
        let found_equals = i < bytes.len();
        if found_equals {
            i += 1;
        }
        while i < bytes.len() && is_whitespace(bytes[i]) {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            return if found_any_key || found_equals {
                Err(bad())
            } else {
                Ok(None)
            };
        }

        let (value, quoted) = if i < bytes.len() && bytes[i] == b'"' {
            let (value, end) = parse_quoted(&line[i + 1..]).ok_or_else(bad)?;
            let remainder = trim(&line[i + 1 + end..]);
            if !remainder.is_empty() && !remainder.starts_with('#') {
                return Err(bad());
            }
            (value, true)
        } else {
            let rest = &line[i..];
            let value = rest.find('#').map_or(rest, |pos| &rest[..pos]);
            (trim(value).to_owned(), false)
        };

        let found_any_value = !value.is_empty();
        if (quoted || found_equals) && !(found_any_key && found_any_value) {
            return Err(bad());
        }
        if found_any_key != found_any_value {
            return Err(bad());
        }
        Ok(found_any_key.then(|| (key.to_owned(), value)))
    }
}

/// Parses the inside of a double-quoted value, where `\"` and `\\` stand for a double quote and
/// a backslash and any other backslash for itself, as in `C:\dir`. Returns the value and the
/// index just past the closing quote, or `None` when there is no closing quote.
///
/// KataGo 1.19.0 `cpp/core/config_parser.cpp` `readDoubleQuotedValue`.
fn parse_quoted(text: &str) -> Option<(String, usize)> {
    let mut value = String::new();
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Some((value, i + 1)),
            '\\' => {
                let escaped = chars.next_if(|&(_, next)| matches!(next, '"' | '\\'));
                value.push(escaped.map_or(c, |(_, next)| next));
            }
            _ => value.push(c),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_keys_are_those_never_read() {
        let mut config = Config::parse_str("a = 1\nb = 2\n").unwrap();
        config.mark_all_keys_used();
        let overrides = parse_comma_separated("c=3, d=4, b=5").unwrap();
        config.apply_overrides(&overrides);
        assert!(!config.contains("zzz"));
        assert_eq!(config.get_int("c", 0, 9).unwrap(), 3);
        assert_eq!(config.unused_keys(), vec!["d".to_owned()]);
    }

    fn parse(text: &str) -> BTreeMap<String, String> {
        Config::parse_str(text).unwrap().key_values
    }

    fn kv(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn reads_keys_values_and_comments() {
        let text = "# comment\nlogDir = model/analysis_logs  # trailing\n\n  maxVisits=500\n\
                    name = \"a \\\"q\\\" # not comment\"  # comment\nempty#x\n";
        let got = Config::parse_str(text);
        // `empty#x` is a key followed by a comment without a value: an error in KataGo.
        assert!(matches!(got, Err(ConfigError::Parse(_))));

        let text = "# comment\nlogDir = model/analysis_logs  # trailing\n\n  maxVisits=500\n\
                    name = \"a \\\"q\\\" # not comment\"  # comment\n";
        assert_eq!(
            parse(text),
            kv(&[
                ("logDir", "model/analysis_logs"),
                ("maxVisits", "500"),
                ("name", "a \"q\" # not comment"),
            ])
        );
    }

    #[test]
    fn rejects_malformed_lines_with_katago_messages() {
        for text in [
            "a b = 1",
            "a = ",
            "a = \"x",
            "a = \"x\" y",
            "= 1",
            "a.b = 1",
        ] {
            let err = Config::parse_str(text).unwrap_err().to_string();
            assert_eq!(
                err, "Could not parse key value pair, line 1 in ''",
                "{text}"
            );
        }
        let err = Config::parse_str("a = 1\na = 2").unwrap_err().to_string();
        assert!(
            err.starts_with("Key 'a' was specified multiple times in "),
            "{err}"
        );
    }

    #[test]
    fn unknown_keys_are_kept() {
        let config = Config::parse_str("someFutureKataGoKey = 3").unwrap();
        assert_eq!(config.get("someFutureKataGoKey"), Some("3"));
    }

    #[test]
    fn overrides_follow_mutex_key_sets() {
        let mut config =
            Config::parse_str("koRule = SIMPLE\nscoringRule = AREA\nmaxVisits = 5").unwrap();
        config
            .apply_override_arg("rules=japanese, maxVisits = ")
            .unwrap();
        assert_eq!(config.key_values, kv(&[("rules", "japanese")]));

        config.apply_override_arg("taxRule=NONE").unwrap();
        assert_eq!(config.key_values, kv(&[("taxRule", "NONE")]));

        let err = config.apply_override_arg("a=1,b").unwrap_err().to_string();
        assert_eq!(err, "Could not parse kv pair, could not find '=' in:b");
    }

    #[test]
    fn only_a_value_given_excludes_other_keys() {
        let mut config = Config::parse_str("koRule = SIMPLE\nnumSearchThreads = 2").unwrap();
        config.apply_override_arg("rules=").unwrap();
        assert!(config.contains("koRule"), "an empty value excludes nothing");
        config
            .apply_override_arg("numSearchThreadsPerAnalysisThread=8")
            .unwrap();
        assert!(!config.contains("numSearchThreads"));
        config
            .apply_alias("numSearchThreadsPerAnalysisThread", "numSearchThreads")
            .unwrap();
        assert_eq!(config.get("numSearchThreads"), Some("8"));

        let mut config = Config::parse_str("whiteBonusPerHandicapStone = 1").unwrap();
        config.apply_override_arg("whiteHandicapBonus=N").unwrap();
        assert_eq!(config.key_values, kv(&[("whiteHandicapBonus", "N")]));
    }

    #[test]
    fn backslashes_escape_only_quotes_and_backslashes() {
        let expected = kv(&[("a", "C:\\dir\\new \"x\", y"), ("b", "1")]);
        let a = r#"a = "C:\dir\\new \"x\", y""#;
        assert_eq!(parse(&format!("{a} # comment\nb = 1")), expected);
        assert_eq!(
            parse_comma_separated(&format!(" {a} ,, b=1, ")).unwrap(),
            expected
        );
        // Without a quote at its start, a value is taken as it is.
        assert_eq!(
            parse_comma_separated(r#"a=C:\\x "y", b="", c=é"#).unwrap(),
            kv(&[("a", r#"C:\\x "y""#), ("b", ""), ("c", "é")])
        );
        for (text, error) in [
            (r#"a=1, b="x"#, r#"missing closing double quote in: b="x"#),
            (
                r#"a= "x" y, b=1"#,
                r#"unexpected characters after closing double quote in:"x" y, b=1"#,
            ),
        ] {
            assert_eq!(
                parse_comma_separated(text).unwrap_err().to_string(),
                format!("Could not parse kv pair, {error}")
            );
        }
    }

    #[test]
    fn alias_moves_the_key() {
        let mut config = Config::parse_str("numSearchThreadsPerAnalysisThread = 4").unwrap();
        config
            .apply_alias("numSearchThreadsPerAnalysisThread", "numSearchThreads")
            .unwrap();
        assert_eq!(config.key_values, kv(&[("numSearchThreads", "4")]));

        let mut config = Config::parse_str("x = 1\ny = 2").unwrap();
        assert!(config.apply_alias("x", "y").is_err());
    }

    #[test]
    fn directive_errors() {
        let err = Config::parse_str("@foo").unwrap_err().to_string();
        assert_eq!(err, "Unsupported @ directive, line 1 in ''");
        let err = Config::parse_str("@includes x.cfg")
            .unwrap_err()
            .to_string();
        assert_eq!(err, "Unsupported @ directive '@includes', line 1 in ''");
    }

    #[test]
    fn reads_the_reference_config() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/config/analysis_threads4.cfg"
        );
        let config = Config::from_file(path).unwrap();
        assert_eq!(config.get("numSearchThreadsPerAnalysisThread"), Some("4"));
        assert_eq!(config.get("reportAnalysisWinratesAs"), Some("BLACK"));
        assert_eq!(config.file_name(), path);
    }

    #[test]
    fn follows_includes_relative_to_the_including_file() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/config/include_main.cfg"
        );
        let config = Config::from_file(path).unwrap();
        assert_eq!(config.key_values, kv(&[("a", "2"), ("b", "3")]));
    }

    /// A new folder of config files, given as name and text.
    fn config_dir(test: &str, files: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("kosumi-config-{test}-{}", std::process::id()));
        for (name, text) in files {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    #[test]
    fn includes_may_nest_repeat_and_be_absolute() {
        let dir = config_dir(
            "nest",
            &[
                ("sub/deep/c.cfg", "c = 3\n@include ../d.cfg\n"),
                ("sub/d.cfg", "d = 4\n"),
                ("sub/b.cfg", "@include deep/c.cfg\n@include d.cfg\nb = 2\n"),
            ],
        );
        let absolute = dir.join("sub/d.cfg");
        let main = dir.join("main.cfg");
        let text = format!("@include sub/b.cfg\n@include {}\n", absolute.display());
        std::fs::write(&main, &text).unwrap();
        let expected = kv(&[("b", "2"), ("c", "3"), ("d", "4")]);
        assert_eq!(Config::from_file(&main).unwrap().key_values, expected);

        // An error after an include is in the including file.
        std::fs::write(&main, text + "bad\n").unwrap();
        let error = Config::from_file(&main).unwrap_err().to_string();
        assert_eq!(
            error,
            format!(
                "Could not parse key value pair, line 3 in '{}'",
                main.display()
            )
        );
    }

    #[test]
    fn a_circular_include_is_an_error() {
        let dir = config_dir(
            "circular",
            &[
                ("a.cfg", "x = 1\n@include sub/b.cfg\n"),
                ("sub/b.cfg", "@include ../a.cfg\n"),
            ],
        );
        let error = Config::from_file(dir.join("a.cfg")).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Circular inclusion of config file '../a.cfg', line 1 in 'sub/b.cfg'"
        );
    }

    #[test]
    fn a_second_file_replaces_keys_and_those_they_exclude() {
        let dir = config_dir(
            "second",
            &[
                ("a.cfg", "koRule = SIMPLE\nnumSearchThreads = 2\nx = 1\n"),
                ("b.cfg", "rules = chinese\nx = 2\n"),
            ],
        );
        let mut config = Config::from_file(dir.join("a.cfg")).unwrap();
        config.override_from_file(dir.join("b.cfg")).unwrap();
        assert_eq!(
            config.key_values,
            kv(&[("numSearchThreads", "2"), ("rules", "chinese"), ("x", "2")])
        );
    }

    #[test]
    fn errors_say_where_the_values_are_from() {
        let error = |config: &Config| config.get_bool("a").unwrap_err().to_string();
        let mut config = Config::parse_str("").unwrap();
        assert_eq!(error(&config), "Could not find key 'a'");
        for _ in 0..2 {
            config.apply_override_arg("a=x").unwrap();
            assert_eq!(
                error(&config),
                "Could not parse 'x' as bool for key 'a' in command-line and query overrides"
            );
        }
        config.file_name = "f.cfg".to_owned();
        assert_eq!(
            error(&config),
            "Could not parse 'x' as bool for key 'a' in config file f.cfg and/or command-line and query overrides"
        );
    }

    #[test]
    fn enabled_values_ignore_case() {
        let config = Config::parse_str("a = Auto\nb = TRUE\nc = No\nd = X").unwrap();
        assert_eq!(config.get_enabled("a").unwrap(), None);
        assert_eq!(config.get_enabled("b").unwrap(), Some(true));
        assert_eq!(config.get_enabled("c").unwrap(), Some(false));
        assert_eq!(
            config.get_enabled("d").unwrap_err().to_string(),
            "Could not parse 'x' as bool or auto for key 'd'"
        );
    }

    #[test]
    fn numbers_parse_as_cpp_streams() {
        for (text, value) in [
            ("1", 1.0),
            (" -0.5 ", -0.5),
            (".25", 0.25),
            ("5.", 5.0),
            ("+2e3", 2000.0),
            ("1E-2", 0.01),
        ] {
            assert_eq!(parse_cpp_double(text), Some(value), "{text}");
        }
        for text in ["", "inf", "nan", "0x10", "1e", "1.5x", ".", "1e400", "- 1"] {
            assert_eq!(parse_cpp_double(text), None, "{text}");
        }
        assert_eq!(parse_cpp_float("0.1"), Some(0.1_f32));
    }

    #[test]
    fn doubles_print_as_cpp_streams() {
        for (value, text) in [
            (0.0, "0"),
            (1.0, "1"),
            (0.01, "0.01"),
            (1e20, "1e+20"),
            (1e50, "1e+50"),
            (100000.0, "100000"),
            (1e6, "1e+06"),
            (0.0001, "0.0001"),
            (1e-8, "1e-08"),
            (-3.0, "-3"),
            (0.2, "0.2"),
            (1_000_000_000.0, "1e+09"),
            (123.4567, "123.457"),
        ] {
            assert_eq!(cpp_g6(value), text, "{value}");
        }
    }

    #[test]
    fn double_range_errors_use_katago_messages() {
        let config = Config::parse_str("a = 2.5\nb = x\n").unwrap();
        assert_eq!(config.get_double("a", 0.0, 3.0).unwrap(), 2.5);
        let e = config.get_double("a", 0.0, 1.0).unwrap_err().to_string();
        assert!(e.starts_with("Key 'a' must be in the range 0 to 1"), "{e}");
        let e = config.get_float("b", 0.01, 5.0).unwrap_err().to_string();
        assert!(
            e.starts_with("Could not parse 'x' as float for key 'b'"),
            "{e}"
        );
    }
}
