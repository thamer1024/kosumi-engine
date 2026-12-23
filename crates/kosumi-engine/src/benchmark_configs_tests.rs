use super::*;

#[cfg(any(feature = "metal", all(feature = "cuda", feature = "opencl")))]
fn names(list: &[Candidate]) -> Vec<&str> {
    list.iter().map(|c| c.name.as_str()).collect()
}

#[cfg(feature = "metal")]
#[test]
fn a_mac_compares_the_neural_engine_mixing_and_both_gpu_nets() {
    let list = candidates(&[BackendKind::Metal, BackendKind::Cpu], false, true);
    assert_eq!(
        names(&list),
        [
            "Neural Engine x1",
            "Neural Engine x2",
            "GPU x1 + Neural Engine x2",
            "GPU x2 + Neural Engine x2",
            "Metal Fused x1",
            "MPSGraph x1",
            "Metal Fused x2",
            "MPSGraph x2",
            "CPU",
        ]
    );
    // iOS does not mix, and a transformer never runs on the Neural Engine.
    let ios = candidates(&[BackendKind::Metal], false, false);
    assert!(!names(&ios).iter().any(|n| n.contains('+')));
    let transformer = candidates(&[BackendKind::Metal], true, true);
    assert!(
        !names(&transformer)
            .iter()
            .any(|n| n.contains("Neural Engine"))
    );
}

#[cfg(all(feature = "cuda", feature = "opencl"))]
#[test]
fn other_backends_compare_one_and_two_server_threads() {
    let list = candidates(&[BackendKind::Cuda, BackendKind::OpenCl], false, false);
    assert_eq!(
        names(&list),
        ["CUDA x1", "CUDA x2", "OpenCL x1", "OpenCL x2"]
    );
}

#[cfg(feature = "metal")]
#[test]
fn a_variant_clears_the_keys_it_does_not_set() {
    let mixed = &candidates(&[BackendKind::Metal], false, true)[2];
    let variant = mixed.variant();
    assert_eq!(variant.backend, BackendKind::Metal);
    let mut config = crate::config::Config::parse_str(
        "metalUseFused = true\nmetalDeviceToUseThread3 = 100\nnumNNServerThreadsPerModel = 1\n",
    )
    .unwrap();
    config.apply_override_arg(&variant.overrides).unwrap();
    assert_eq!(config.get("numNNServerThreadsPerModel"), Some("3"));
    assert_eq!(config.get("metalDeviceToUseThread0"), Some("0"));
    assert_eq!(config.get("metalDeviceToUseThread2"), Some("100"));
    assert_eq!(config.get("metalDeviceToUseThread3"), None);
    assert_eq!(config.get("metalUseFused"), None);
}

/// A configuration on the GPU (`gpu` threads) and the Neural Engine (`ane` threads).
fn on_devices(name: &str, gpu: usize, ane: usize) -> Candidate {
    let devices = std::iter::repeat_n("0", gpu).chain(std::iter::repeat_n("100", ane));
    let settings = DEVICE_KEYS
        .iter()
        .zip(devices)
        .map(|(k, d)| (*k, d.to_owned()))
        .collect();
    Candidate::new(name, BackendKind::Auto, settings, None)
}

fn tried(candidate: Candidate, speeds: &[f64]) -> Tried {
    Tried {
        runs: speeds
            .iter()
            .map(|&s| Run {
                visits_per_second: s,
                seconds_per_position: 1.0,
                device: candidate.name.clone(),
            })
            .collect(),
        candidate,
        skipped: None,
    }
}

#[test]
fn a_header_alone_is_measured_on_the_neural_engine_alone() {
    let alone = |c: &Candidate| c.is_on_the_neural_engine_alone();
    assert!(alone(&on_devices("ane", 0, 1)));
    assert!(alone(&on_devices("ane2", 0, 2)));
    assert!(!alone(&on_devices("mix", 1, 2)));
    assert!(!alone(&on_devices("gpu", 2, 0)));
    // Not the CPU, which names no devices.
    let list = candidates(&[BackendKind::Cpu], false, false);
    assert!(!list.is_empty() && !list.iter().any(alone));
}

#[test]
fn memory_order_follows_what_each_configuration_holds() {
    let cpu = Candidate::new("CPU", BackendKind::Cpu, Vec::new(), None);
    let order = [
        cpu.memory_order(),
        on_devices("ane", 0, 2).memory_order(),
        on_devices("gpu", 1, 0).memory_order(),
        Candidate::new("other", BackendKind::Auto, Vec::new(), None).memory_order(),
        on_devices("mix12", 1, 2).memory_order(),
        on_devices("mix22", 2, 2).memory_order(),
        Candidate::new(
            "fused",
            BackendKind::Auto,
            vec![(USE_FUSED, "true".to_owned())],
            None,
        )
        .memory_order(),
    ];
    assert_eq!(order, [0, 1, 4, 4, 2, 3, 5]);
}

#[test]
fn the_slower_run_counts_and_memory_decides_among_the_fast() {
    let list = [
        tried(on_devices("ane", 0, 2), &[3990.0, 3870.0]),
        // Fastest in one run, but its slower run is what counts.
        tried(on_devices("mix22", 2, 2), &[5000.0, 4990.0]),
        tried(on_devices("mix12", 1, 2), &[4800.0, 4760.0]),
        tried(on_devices("gpu", 2, 0), &[1500.0, 1510.0]),
    ];
    assert_eq!(list[1].speed(), Some(4990.0));
    // "mix12" is within 5% of "mix22" and holds less memory.
    assert_eq!(choose(&list), Some(2));
    // Without it, the fastest.
    assert_eq!(choose(&[list[0].clone(), list[1].clone()]), Some(1));
    // Of two that hold alike, the faster.
    let alike = [
        tried(on_devices("a", 1, 0), &[100.0]),
        tried(on_devices("b", 2, 0), &[103.0]),
    ];
    assert_eq!(choose(&alike), Some(1));
    let mut skipped = tried(on_devices("x", 0, 1), &[]);
    skipped.skipped = Some("no net".to_owned());
    assert_eq!(choose(&[skipped]), None);
}

#[test]
fn positions_fit_the_time_at_the_configurations_own_speed() {
    // 500 visits a position: a GPU at 1000 visits/s gets all of them in 20 s, a CPU at 45 one.
    assert_eq!(fit_positions(20.0, 1000.0), CONFIG_POSITIONS);
    assert_eq!(fit_positions(20.0, 45.0), 1);
    // The bounds: exactly 5 s for 10 positions, and no speed at all.
    assert_eq!(fit_positions(5.0, 1000.0), 10);
    assert_eq!(fit_positions(4.9, 1000.0), 9);
    assert_eq!(fit_positions(20.0, 0.0), 1);
}

#[test]
fn the_threads_get_the_positions_that_fit() {
    let request = Request {
        visits: 800,
        threads: None,
        num_positions: 10,
        seconds_per_game_move: 5.0,
        board_size: 19,
        tune_all: true,
        save: false,
        max_seconds: 600.0,
    };
    // 30 s for each of 8 measurements: at 0.2 s a position, all 10 positions.
    assert_eq!(thread_positions(240.0, 4000.0, &request), 10);
    // At 8 s a position, 3.
    assert_eq!(thread_positions(240.0, 100.0, &request), 3);
    // A very slow machine still measures 2.
    assert_eq!(thread_positions(240.0, 40.0, &request), 2);
    // The time expected: 8 measurements of 10 positions at 0.2 s.
    assert!((thread_seconds(240.0, 4000.0, &request) - 16.0).abs() < 1e-9);
    // Too slow to finish its searches, it is cut short at the time allowed.
    assert!((thread_seconds(240.0, 40.0, &request) - 240.0).abs() < 1e-9);
    // Before any speed is known, the time allowed.
    assert!((thread_seconds(240.0, 0.0, &request) - 240.0).abs() < 1e-9);
}

#[cfg(feature = "metal")]
#[test]
fn the_recommendation_is_in_katagos_keys() {
    let mixed = &candidates(&[BackendKind::Metal], false, true)[3];
    let settings = recommended(mixed, 8, 1);
    let get = |k: &str| {
        settings
            .iter()
            .find(|(key, _)| key == k)
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(get("nnBackend"), Some("Metal"));
    assert_eq!(get("numNNServerThreadsPerModel"), Some("4"));
    assert_eq!(get("metalDeviceToUseThread3"), Some("100"));
    assert_eq!(get("numSearchThreadsPerAnalysisThread"), Some("8"));
    assert_eq!(get("nnMaxBatchSize"), Some("8"));
}

#[test]
fn the_cpu_is_recommended_its_threads() {
    let cpu = &candidates(&[BackendKind::Cpu], false, false)[0];
    let settings = recommended(cpu, 4, 1);
    assert!(settings.iter().any(|(k, _)| k == "numEigenThreadsPerModel"));
    assert!(!settings.iter().any(|(k, _)| k == "nnMaxBatchSize"));
}
