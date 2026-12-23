use super::*;

/// A new, empty folder for one test.
fn fresh_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kosumi-tuning-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A model file of `bytes` bytes in `dir`: only its name and size reach the fingerprint.
fn model_in(dir: &Path, bytes: usize) -> PathBuf {
    let path = dir.join("kata1-b10c128-s1-d2.bin.gz");
    std::fs::write(&path, vec![0_u8; bytes]).unwrap();
    path
}

/// Saves `body` for `model` under `home` as measured on `fingerprint`.
fn save_for(home: &Path, model: &Path, fingerprint: &str, body: &str) -> PathBuf {
    let dir = home.join(TUNING_DIR);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(saved_name(&model_stem(model), fingerprint));
    std::fs::write(
        &path,
        format!("# measured by a test\n{FOR_PREFIX}{fingerprint}\n{body}"),
    )
    .unwrap();
    path
}

#[test]
fn nothing_saved_is_none() {
    let home = fresh_dir("none");
    let model = model_in(&home, 10);
    let found = find(&home, &model, &fingerprint(&model, BackendKind::Auto));
    assert_eq!(
        found,
        Tuning {
            state: TuningState::None,
            file: None
        }
    );
}

#[test]
fn a_file_measured_here_is_used() {
    let home = fresh_dir("saved");
    let model = model_in(&home, 10);
    let here = fingerprint(&model, BackendKind::Auto);
    let path = save_for(&home, &model, &here, "nnMaxBatchSize = 8\n");
    let found = find(&home, &model, &here);
    assert_eq!(
        found,
        Tuning {
            state: TuningState::Saved,
            file: Some(path)
        }
    );
}

#[test]
fn a_file_measured_elsewhere_is_stale() {
    let home = fresh_dir("stale");
    let model = model_in(&home, 10);
    let before = fingerprint(&model, BackendKind::Auto);
    let path = save_for(&home, &model, &before, "nnMaxBatchSize = 8\n");
    // The model file changed, as a new net of the same name would.
    model_in(&home, 11);
    let now = fingerprint(&model, BackendKind::Auto);
    assert_ne!(before, now);
    let found = find(&home, &model, &now);
    assert_eq!(
        found,
        Tuning {
            state: TuningState::Stale,
            file: Some(path)
        }
    );
    // Asking for another backend is another machine's settings too.
    let cpu = fingerprint(&model, BackendKind::Cpu);
    assert_eq!(find(&home, &model, &cpu).state, TuningState::Stale);
}

#[test]
fn a_file_of_another_model_is_not_this_ones() {
    let home = fresh_dir("other");
    let model = model_in(&home, 10);
    let other = home.join("kata1-b10c128-s1-d2-human.bin.gz");
    std::fs::write(&other, [0_u8; 10]).unwrap();
    save_for(&home, &other, &fingerprint(&other, BackendKind::Auto), "");
    let found = find(&home, &model, &fingerprint(&model, BackendKind::Auto));
    assert_eq!(found.state, TuningState::None);
}

#[test]
fn saved_settings_replace_the_files_but_not_the_overrides() {
    let home = fresh_dir("layers");
    let model = model_in(&home, 10);
    let here = fingerprint(&model, BackendKind::Auto);
    let body = "numSearchThreadsPerAnalysisThread = 8\nnnMaxBatchSize = 8\nnumNNServerThreadsPerModel = 4\n";
    save_for(&home, &model, &here, body);
    // An app's template, which names the search threads by the engine's name.
    let mut config =
        Config::parse_str("numSearchThreads = 4\nnnMaxBatchSize = 4\nmaxVisits = 500\n").unwrap();
    let tuning = apply_saved(&mut config, &home, &model, BackendKind::Auto).unwrap();
    assert_eq!(tuning.state, TuningState::Saved);
    config.apply_override_arg("nnMaxBatchSize=16").unwrap();
    config
        .apply_alias(SEARCH_THREADS_KEYS.0, SEARCH_THREADS_KEYS.1)
        .unwrap();
    assert_eq!(config.get("numSearchThreads"), Some("8"));
    assert_eq!(config.get("nnMaxBatchSize"), Some("16"));
    assert_eq!(config.get("numNNServerThreadsPerModel"), Some("4"));
    assert_eq!(config.get("maxVisits"), Some("500"));
}

#[test]
fn stale_settings_are_not_used() {
    let home = fresh_dir("unused");
    let model = model_in(&home, 10);
    save_for(&home, &model, "another machine", "nnMaxBatchSize = 8\n");
    let mut config = Config::parse_str("nnMaxBatchSize = 4\n").unwrap();
    let tuning = apply_saved(&mut config, &home, &model, BackendKind::Auto).unwrap();
    assert_eq!(tuning.state, TuningState::Stale);
    assert_eq!(config.get("nnMaxBatchSize"), Some("4"));
}

#[test]
fn a_model_is_named_without_its_extensions() {
    assert_eq!(model_stem(Path::new("/m/kata1-b10.bin.gz")), "kata1-b10");
    assert_eq!(model_stem(Path::new("kata1-b10.txt.gz")), "kata1-b10");
    assert_eq!(
        model_stem(Path::new("b18c384nbt-humanv0.bin.gz")),
        "b18c384nbt-humanv0"
    );
    assert_eq!(TuningState::Stale.label(), "stale");
}

#[test]
fn meminfo_gives_the_total_in_bytes() {
    let text = "MemTotal:       16303448 kB\nMemFree:         1000 kB\n";
    assert_eq!(mem_total(text), Some(16_303_448 * 1024));
    assert_eq!(mem_total("MemFree: 1 kB\n"), None);
}

#[test]
fn a_saved_file_is_found_and_replaces_the_stale_ones() {
    let home = fresh_dir("save");
    let model = model_in(&home, 10);
    let stale = save_stale(&home, &model);
    let settings = vec![
        ("nnBackend".to_owned(), "Metal".to_owned()),
        (
            "numSearchThreadsPerAnalysisThread".to_owned(),
            "8".to_owned(),
        ),
    ];
    let comments = vec!["device: test\nsecond line".to_owned()];
    let path = super::save(&home, &model, BackendKind::Auto, &comments, &settings).unwrap();
    assert!(!stale.exists());
    let here = fingerprint(&model, BackendKind::Auto);
    assert_eq!(
        find(&home, &model, &here),
        Tuning {
            state: TuningState::Saved,
            file: Some(path.clone())
        }
    );
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("# device: test\n# second line\n"));
    let config = Config::from_file(&path).unwrap();
    assert_eq!(config.get("nnBackend"), Some("Metal"));
    assert_eq!(config.get("numSearchThreadsPerAnalysisThread"), Some("8"));
}

/// A file of `model` measured on another machine.
fn save_stale(home: &Path, model: &Path) -> PathBuf {
    save_for(home, model, "another machine", "nnMaxBatchSize = 8\n")
}

#[test]
fn dates_are_utc() {
    assert_eq!(utc_date_time(0), "1970-01-01 00:00");
    assert_eq!(utc_date_time(951_782_400), "2000-02-29 00:00");
    assert_eq!(utc_date_time(1_797_832_158), "2026-12-21 05:49");
}
