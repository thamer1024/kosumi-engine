//! The fields of the special actions that apply to every matching query: `terminate`,
//! `terminate_all` and `set_focus`. KataGo 1.19.0 `cpp/command/analysis.cpp` `requestLoop`.

use serde_json::{Map, Value};

use crate::json_fields::int_array;

/// A bad field: its name and the error text.
pub(crate) type FieldError = (String, String);

/// The fields of each of these actions, sorted. KataGo `broadActionKeys`.
const BROAD_ACTION_KEYS: &[(&str, &[&str])] = &[
    ("terminate", &["terminateId", "turnNumbers"]),
    ("terminate_all", &["turnNumbers"]),
    (
        "set_focus",
        &[
            "focusMoves",
            "focusProb",
            "focusWeights",
            "targetId",
            "turnNumbers",
        ],
    ),
];
/// The most single-character changes for which another field's name counts as a typo. KataGo
/// `requestLoop`.
const MAX_TYPO_EDIT_DISTANCE: usize = 1;

/// Refuses an action with a field whose name is a likely typo of one of the action's own:
/// without the field, the action could change far more queries than intended. Other actions
/// and other extra fields pass.
pub(crate) fn check_typos(action: &str, input: &Map<String, Value>) -> Result<(), FieldError> {
    let Some((_, keys)) = BROAD_ACTION_KEYS.iter().find(|(name, _)| *name == action) else {
        return Ok(());
    };
    let others = input
        .keys()
        .map(String::as_str)
        .filter(|k| !matches!(*k, "id" | "action") && !keys.contains(k));
    for field in others {
        let typo_of = keys
            .iter()
            .find(|key| case_insensitive_edit_distance(field, key) <= MAX_TYPO_EDIT_DISTANCE);
        if let Some(key) = typo_of {
            return Err((
                field.to_owned(),
                format!(
                    "Field looks like a typo of '{key}', so the '{action}' action was not performed (set warnUnusedFields=false in the config to disable this check)"
                ),
            ));
        }
    }
    Ok(())
}

/// The number of single-byte insertions, deletions or substitutions to turn one string into
/// the other, ignoring ASCII case. KataGo `caseInsensitiveEditDistance`.
fn case_insensitive_edit_distance(a: &str, b: &str) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.bytes().enumerate() {
        let mut cur = vec![i + 1];
        for (j, y) in b.bytes().enumerate() {
            let substitute_cost = prev[j] + usize::from(!x.eq_ignore_ascii_case(&y));
            cur.push(substitute_cost.min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The string that names the queries to apply an action to.
pub(crate) fn target_id(
    input: &Map<String, Value>,
    action: &str,
    field: &str,
) -> Result<String, FieldError> {
    input
        .get(field)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            (
                field.to_owned(),
                format!("Requests for a {action} action must have a string \"{field}\" field"),
            )
        })
}

/// The optional `turnNumbers`, to `verb_phrase`.
pub(crate) fn turn_numbers(
    input: &Map<String, Value>,
    verb_phrase: &str,
) -> Result<Option<Vec<i32>>, FieldError> {
    let Some(value) = input.get("turnNumbers") else {
        return Ok(None);
    };
    int_array(value).map(Some).ok_or_else(|| {
        (
            "turnNumbers".to_owned(),
            format!("If provided, must be an array of integers indicating turns to {verb_phrase}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(text: &str) -> Map<String, Value> {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn edit_distance_ignores_case() {
        for (a, b, distance) in [
            ("turnNumbers", "TURNNUMBERS", 0),
            ("turnNumber", "turnNumbers", 1),
            ("turnxNumbers", "turnNumbers", 1),
            ("turnNumberz", "turnNumbers", 1),
            ("trunNumbers", "turnNumbers", 2),
            ("", "abc", 3),
            ("abc", "", 3),
        ] {
            assert_eq!(case_insensitive_edit_distance(a, b), distance, "{a} {b}");
        }
    }

    #[test]
    fn only_near_names_of_the_actions_own_fields_are_typos() {
        let field_of = |action: &str, text: &str| check_typos(action, &object(text)).err();
        let (field, message) = field_of(
            "terminate",
            r#"{"id":"t","action":"terminate","terminateId":"x","turnNumber":[1],"zturnNumbers":1}"#,
        )
        .unwrap();
        assert_eq!(field, "turnNumber");
        assert!(message.starts_with(
            "Field looks like a typo of 'turnNumbers', so the 'terminate' action was not performed"
        ));
        assert_eq!(field_of("terminate", r#"{"trunNumbers":[1]}"#), None);
        // `terminateIds` is near a field of `terminate`, not of `terminate_all`.
        assert_eq!(field_of("terminate_all", r#"{"terminateIds":"x"}"#), None);
        assert!(field_of("terminate", r#"{"terminateIds":"x"}"#).is_some());
        assert_eq!(field_of("query_version", r#"{"turnNumber":[1]}"#), None);
    }

    #[test]
    fn turn_numbers_are_whole_numbers() {
        let read = |text: &str| turn_numbers(&object(text), "terminate");
        assert_eq!(read("{}"), Ok(None));
        assert_eq!(read(r#"{"turnNumbers":[1,2.0]}"#), Ok(Some(vec![1, 2])));
        for bad in ["[1,2.5]", "[true]", "[\"2\"]", "3", "[2147483648]"] {
            let (field, message) = read(&format!(r#"{{"turnNumbers":{bad}}}"#)).unwrap_err();
            assert_eq!(field, "turnNumbers");
            assert_eq!(
                message,
                "If provided, must be an array of integers indicating turns to terminate"
            );
        }
    }
}
