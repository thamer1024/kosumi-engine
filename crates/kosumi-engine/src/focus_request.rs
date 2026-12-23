//! The fields that ask for a root focus, in an analysis query and in the `set_focus` action.
//! KataGo 1.19.0 `cpp/command/analysis.cpp`.

use serde_json::{Map, Value};

use crate::action_fields::{FieldError, target_id, turn_numbers};
use crate::query::LOCS_FORMAT;

/// The probability of a focus playout when `focusMoves` comes without `focusProb`. KataGo
/// `DEFAULT_FOCUS_PROB`.
pub(crate) const DEFAULT_FOCUS_PROB: f64 = 0.5;
/// KataGo's error text for a bad `focusProb`.
const PROB_FORMAT: &str = "Must be a number from 0.0 to 1.0";
const WEIGHTS_FORMAT: &str =
    "Must be an array of positive numbers with the same length as focusMoves";

/// The weights of `num_moves` focus moves, 1 each without `focusWeights`. KataGo
/// `parseFocusWeights`.
pub(crate) fn weights(
    input: &Map<String, Value>,
    num_moves: usize,
) -> Result<Vec<f64>, FieldError> {
    let Some(value) = input.get("focusWeights") else {
        return Ok(vec![1.0; num_moves]);
    };
    value
        .as_array()
        .filter(|items| items.len() == num_moves)
        .and_then(|items| {
            items
                .iter()
                .map(|v| v.as_f64().filter(|w| w.is_finite() && *w > 0.0))
                .collect()
        })
        .ok_or_else(|| ("focusWeights".to_owned(), WEIGHTS_FORMAT.to_owned()))
}

/// `focusProb`, or its default.
pub(crate) fn prob(input: &Map<String, Value>) -> Result<f64, FieldError> {
    let Some(value) = input.get("focusProb") else {
        return Ok(DEFAULT_FOCUS_PROB);
    };
    value
        .as_f64()
        .filter(|p| (0.0..=1.0).contains(p))
        .ok_or_else(|| ("focusProb".to_owned(), PROB_FORMAT.to_owned()))
}

/// A `set_focus` action. Its moves are still text, since each query they apply to may have
/// another board size.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SetFocus {
    pub(crate) target_id: String,
    /// The turns to change, or every turn if `None`.
    pub(crate) turn_numbers: Option<Vec<i32>>,
    pub(crate) moves: Vec<String>,
    pub(crate) weights: Vec<f64>,
    pub(crate) prob: f64,
}

impl SetFocus {
    /// Reads the action's fields, in KataGo's order, so that the first bad one gives the same
    /// error.
    pub(crate) fn parse(input: &Map<String, Value>) -> Result<Self, FieldError> {
        let target_id = target_id(input, "set_focus", "targetId")?;
        let turn_numbers = turn_numbers(input, "change the focus of")?;
        let moves = match input.get("focusMoves") {
            None => Vec::new(),
            Some(value) => value
                .as_array()
                .and_then(|items| {
                    items
                        .iter()
                        .map(|v| v.as_str().map(str::to_owned))
                        .collect::<Option<Vec<String>>>()
                })
                .ok_or_else(|| ("focusMoves".to_owned(), LOCS_FORMAT.to_owned()))?,
        };
        let weights = weights(input, moves.len())?;
        let prob = prob(input)?;
        Ok(Self {
            target_id,
            turn_numbers,
            moves,
            weights,
            prob,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<SetFocus, FieldError> {
        SetFocus::parse(&serde_json::from_str(text).unwrap())
    }

    #[test]
    fn a_target_alone_cancels_the_focus() {
        let focus = parse(r#"{"targetId":"a"}"#).unwrap();
        assert_eq!(focus.target_id, "a");
        assert_eq!(focus.turn_numbers, None);
        assert!(focus.moves.is_empty() && focus.weights.is_empty());
        assert_eq!(focus.prob, DEFAULT_FOCUS_PROB);
    }

    #[test]
    fn moves_weigh_the_same_by_default() {
        let focus =
            parse(r#"{"targetId":"a","turnNumbers":[2],"focusMoves":["C3","pass"]}"#).unwrap();
        assert_eq!(focus.turn_numbers, Some(vec![2]));
        assert_eq!(focus.moves, ["C3", "pass"]);
        assert_eq!(focus.weights, [1.0, 1.0]);
    }

    #[test]
    fn the_first_bad_field_is_reported() {
        for (text, field) in [
            (r#"{"turnNumbers":"x"}"#, "targetId"),
            (r#"{"targetId":1}"#, "targetId"),
            (
                r#"{"targetId":"a","turnNumbers":[1.5],"focusMoves":1}"#,
                "turnNumbers",
            ),
            (
                r#"{"targetId":"a","focusMoves":[1],"focusWeights":1}"#,
                "focusMoves",
            ),
            (
                r#"{"targetId":"a","focusWeights":[1],"focusProb":2}"#,
                "focusWeights",
            ),
            (r#"{"targetId":"a","focusProb":1.1}"#, "focusProb"),
            (r#"{"targetId":"a","focusProb":"0.5"}"#, "focusProb"),
        ] {
            assert_eq!(parse(text).unwrap_err().0, field, "{text}");
        }
    }

    #[test]
    fn weights_are_positive_and_as_many_as_the_moves() {
        let read = |text: &str| {
            let input: Map<String, Value> = serde_json::from_str(text).unwrap();
            weights(&input, 2)
        };
        assert_eq!(read(r#"{"focusWeights":[3,0.5]}"#), Ok(vec![3.0, 0.5]));
        for bad in [
            "[1]",
            "[1,2,3]",
            "[1,0]",
            "[1,-1]",
            "[1,\"1\"]",
            "[1,true]",
            "{}",
        ] {
            let text = format!(r#"{{"focusWeights":{bad}}}"#);
            assert!(read(&text).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_probability_includes_its_ends() {
        let read = |text: &str| {
            let input: Map<String, Value> = serde_json::from_str(text).unwrap();
            prob(&input)
        };
        assert_eq!(read(r#"{"focusProb":0}"#), Ok(0.0));
        assert_eq!(read(r#"{"focusProb":1.0}"#), Ok(1.0));
        assert!(read(r#"{"focusProb":-0.001}"#).is_err());
    }
}
