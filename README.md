# kosumi-engine

[日本語](README.ja.md)

kosumi-engine is a Rust port of the analysis engine of [KataGo](https://github.com/lightvector/KataGo)
v1.18.1. It answers the same JSON requests as `katago analysis`, but inside the calling
process, as a library, so that a single app can carry its own Go AI. (*Kosumi* is the Go
term for a diagonal move.)

**This is not KataGo, and it is not made or endorsed by KataGo's authors.** Please do not
report problems with kosumi-engine to the KataGo project.

## Acknowledgements

kosumi-engine exists only because of KataGo. Its search, its neural network design, its
evaluation code and its GPU kernels are the work of David J Wu ("lightvector") and the other
contributors to KataGo, and the networks it runs come from KataGo's public distributed
training run at [katagotraining.org](https://katagotraining.org/), made possible by the many
people who contribute their computers to it. Thank you to all of them, and to Jane Street for
supporting KataGo's earlier training runs.

The port follows KataGo's C++ as closely as it can: ported functions and constants name the
KataGo source they come from, and the results are checked number by number against KataGo
itself. Where it differs, it is a choice for that app (below), not an improvement on KataGo; the
differences and their reasons are listed in [DIFFERENCES.md](DIFFERENCES.md).

If you want a strong Go engine, or the newest one, use [KataGo](https://github.com/lightvector/KataGo).

## Why this port exists

kosumi-engine was written to build one app: a Go app for children that runs on many kinds of
devices, from tablets to personal computers (iPad, Android, Windows, Mac). There the app has
to be a single program, without starting and talking to a separate engine process. So the
analysis engine was rewritten as a Rust library that the app calls directly.

Because of that:

- Only what the app needs is ported. The search, the human-style model (`humanSLProfile`),
  ownership and the rest of the analysis answers are kept; self-play, training, contributing,
  the opening book, GTP and commands other than `analysis`, time controls and a few search
  extras are left out ([DIFFERENCES.md](DIFFERENCES.md)).
- Some parts work differently from KataGo where the app is better served, for example the
  batch size on the CPU and CUDA Graphs on NVIDIA GPUs ([DIFFERENCES.md](DIFFERENCES.md)).

## It may not follow KataGo

kosumi-engine is a port of KataGo v1.18.1, made for that app. **It may not follow later versions
of KataGo.** New features, fixes and network formats in KataGo after v1.18.1 may never come
here, and kosumi-engine may change in ways that suit the app rather than KataGo. It is also an
experiment that may be dropped.

## What it can do

- **As a Rust library** (`kosumi_engine`): start an `Engine` with the same arguments as
  `katago analysis -model -human-model -config -override-config`, send request lines with
  `Engine::send`, and receive answer lines through a callback.

  ```rust
  use kosumi_engine::{BackendKind, Engine, EngineArgs};

  let args = EngineArgs {
      model: "kata1-b10c128-s1141046784-d204142634.txt.gz".into(),
      configs: vec!["analysis.cfg".into()],
      backend: BackendKind::Auto,
      ..EngineArgs::default()
  };
  let (engine, info) = Engine::start(&args, |line| println!("{line}"))?;
  engine.send(r#"{"id":"a","moves":[["B","Q16"]],"rules":"japanese","komi":6.5,"boardXSize":19,"boardYSize":19,"analyzeTurns":[1]}"#);
  engine.finish();
  ```

- **As a program**, a drop-in for `katago analysis` on standard input and output:

  ```
  kosumi-engine analysis -model FILE [-human-model FILE] -config FILE [-override-config K=V,...] [-backend NAME]
  ```

- **Requests**: analysis queries (`moves`, `initialStones`, `rules`, `komi`, `analyzeTurns`,
  `maxVisits`, `allowMoves`, `includeOwnership`, `includePolicy`, `overrideSettings`,
  `priority` and so on), `query_version`, `query_models`, `clear_cache`, `terminate`,
  `terminate_all`, and `benchmark` (kosumi-engine's own). Answers have KataGo's form.
  See [KataGo's Analysis Engine documentation](https://github.com/lightvector/KataGo/blob/v1.18.1/docs/Analysis_Engine.md)
  for the fields.
- **Networks**: KataGo's model files as they are: convolutional nets (such as b10c128,
  b18c384nbt), the human SL net, and transformer nets (such as tf3), model versions 8 to 17.
- **Backends**:

  | Backend | Feature | Ported from |
  |---|---|---|
  | CPU | (always) | KataGo's Eigen backend |
  | OpenCL | `opencl` | KataGo's OpenCL backend and tuner, with its kernels |
  | CUDA | `cuda` | KataGo's CUDA backend, with its kernels |
  | TensorRT | `tensorrt` | KataGo's TensorRT backend |
  | Metal | `metal` | Metal Fused (a fork of KataGo's Metal backend) |
  | wgpu (Vulkan, DirectX 12, Metal) | `wgpu` | kosumi-engine's own, for devices without OpenCL |

  `-backend auto` (the program's default) takes the first built-in backend that starts.

## Building

```
cargo build --release
cargo build --release --features "opencl cuda tensorrt wgpu"
```

The NVIDIA backends load NVIDIA's libraries when they start
([DIFFERENCES.md](DIFFERENCES.md#nvidia-runtime)); building TensorRT needs its headers
(`crates/kosumi-engine/build.rs`). No network files are included: download them from
[katagotraining.org](https://katagotraining.org/).

## Status

Experimental. The engine is checked against KataGo v1.18.1: one network evaluation against
`kata-raw-nn` and `kata-raw-human-nn`, and the search's answers against `katago analysis`
with one thread and no noise ([DIFFERENCES.md](DIFFERENCES.md#how-kosumi-engine-is-checked-against-katago)).
It has run on Linux and Windows. The Metal backend is
checked only in a CPU emulation so far, and Mac, iPad and Android are not tried yet.

## License

MIT ([LICENSE](LICENSE)). kosumi-engine contains code ported from KataGo, which is under the MIT license, and OpenCL
kernels that KataGo takes from CLBlast (Apache 2.0). Their copyright and license texts are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The networks have their own license, given
where you download them.
