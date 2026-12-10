//! Compares rule parsing with KataGo 1.18.1 (`tools/cpp-probe/rules_probe` on
//! `tests/data/rules_inputs.txt`, saved in `tests/data/rules_katago.jsonl`).

use std::path::Path;

use kosumi_engine::game::rules::Rules;
use serde_json::{Value, json};

#[test]
fn rules_parse_like_katago() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/rules_katago.jsonl");
    let text = std::fs::read_to_string(path).unwrap();
    for line in text.lines() {
        let expected: Value = serde_json::from_str(line).unwrap();
        let input = expected["input"].as_str().unwrap();
        let actual = match Rules::parse(input) {
            Ok(r) => json!({"input": input, "rules": r.to_json(false, false)}),
            Err(e) => json!({"input": input, "error": e.0}),
        };
        assert_eq!(actual, expected, "{input}");
    }
}
