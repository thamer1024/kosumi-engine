# Differences from KataGo

kosumi-engine ports KataGo v1.18.1 (commit 92ee95c) as closely as it can: functions, data
layout, threads, the order of floating-point operations and GPU kernels follow KataGo's C++,
and comments name the KataGo source each part comes from. This file lists where kosumi-engine is
not the same, and why. "KataGo" below means KataGo v1.18.1.

Most differences come from one aim: running inside a single app (an app for children, on
tablets and personal computers) rather than as a separate process.

## What is ported, and what is not

Ported: the board, rules and history; the neural net inputs; model loading; the search
(threads, tree, graph search, PUCT, FPU, LCB, subtree value bias, noise, `allowMoves` and
`avoidMoves`, the human SL model and `humanSLProfile`); the NN evaluation queue and server
threads; the NN cache; the analysis engine's request reading, priorities, `terminate`, the
reports during a search and the JSON answers; the CPU (Eigen), OpenCL, CUDA, TensorRT and
Metal backends.

Not ported: contributing and distributed training, self-play and training data, the opening
book, GTP and every command except `analysis`, time controls for games, the pattern bonus,
the anti-mirror handling, `useEvalCache`, models before version 8, reading `.onnx` models,
ROCm, Core ML, and `katago tuner` as a command (the OpenCL tuner itself is ported).

## The interface

- **A library.** `Engine::start` takes what `katago analysis -model -human-model -config
  -override-config` takes and calls back with each answer line; `Engine::send` is one line of
  standard input; `Engine::finish` is the end of standard input. Answers arrive in KataGo's
  order and are written byte for byte as KataGo writes them (nlohmann::json's `dump()`).
- **The program** `kosumi-engine analysis` has KataGo's arguments plus `-backend`
  (`auto`, `cpu`, `opencl`, `cuda`, `tensorrt`, `metal`, `wgpu`). It does not take
  `-analysis-threads` or `-quit-without-waiting`.
- **`query_version`** answers KataGo's own version and git hash, so that an app can switch
  between kosumi-engine and KataGo. `StartInfo::engine_name` tells them apart.
- **`benchmark`**, an action KataGo's analysis engine does not have. KataGo's
  `katago benchmark` command runs in its own process; a library is easier to use through the
  same requests. It ports KataGo's built-in games and positions, thread search, Elo estimate
  and recommendation, and answers in JSON. Unlike KataGo's command, it searches with the
  engine's analysis settings and skips the extra GPU tests (`doExtraGpuTuning`).
- **Nothing is written to the console or a log.** The library runs inside an app, so it never
  writes to standard output, standard error or a log file, and never ends the process
  (`tests/library_writes_nothing.rs` checks the sources). What KataGo writes to standard error
  or its log while starting (the OpenCL tuner's progress, TensorRT's errors) comes back in
  `StartInfo::messages`; later messages wait for `kosumi_engine::take_messages()`. The human model
  and profile warnings are in `StartInfo::warnings`. The `kosumi-engine` program writes all of
  them to standard error, as KataGo does. The warning about unused config keys is not ported,
  because kosumi-engine reads fewer keys than KataGo and would warn where KataGo does not.
- **`StartInfo`** also gives the git revision the engine was built from (`git_rev`) and the
  settings in effect (`config`, sorted by key, after includes and overrides, as KataGo's
  `ConfigParser::getAllKeyVals`; `numSearchThreadsPerAnalysisThread` appears as
  `numSearchThreads`, the name KataGo maps it to).
- **`EngineArgs::home_data_dir`** names the folder for the engine's data (TensorRT plans and
  timing caches, OpenCL tuning, the record of backend starts, Metal's choice of net). It
  replaces the config's `homeDataDir`; without either, KataGo's default (`KataGoData` beside
  the program on Windows, `~/.katago` elsewhere).
- **Errors.** A line that is not JSON gets KataGo's message frame, but the parser's own words
  differ (serde_json, not nlohmann::json). Bytes that are not UTF-8 are replaced rather than
  rejected. A location off the board is an error rather than undefined behaviour. A failing
  network evaluation is returned as an error rather than ending the process. A human model
  without an initialized `humanSLProfile` gives KataGo's message as an error answer.

## The `benchmark` action

A request (every field may be left out; the names follow `katago benchmark`'s options):

| Field | Meaning | Default (KataGo's) |
|---|---|---|
| `id`, `action` | `"action":"benchmark"` | |
| `visits` | visits per position (`-visits`) | 80 on the CPU, 800 on a GPU |
| `threads` | the thread counts to try (`-threads`); without it, the best is searched for (`-tune`) | search |
| `numPositions` | positions (`-numpositions`) | 10 |
| `boardSize` | 9, 13 or 19 (`-boardsize`), positions from KataGo's built-in games | 19 |
| `secondsPerGameMove` | expected seconds per move (`-time`), for the Elo estimate | 5 |

Answers repeat the request's fields with the values used and add:

- `isDuringBenchmark`: `true` after each thread count, then one last answer with `false`.
- `backend` and `device`: what was measured.
- `results[]`: for each thread count, `numSearchThreads`, `positions`, `seconds`, `visits`,
  `visitsPerSecond`, `nnEvalsPerSecond`, `nnBatchesPerSecond`, `avgBatchSize` and `eloDiff`
  (KataGo's estimate, against the first row).
- `recommended`: `{"numSearchThreadsPerAnalysisThread": n}`, in the last answer only.
- `terminated: true` when stopped by `terminate` or `terminate_all`, with the results so far.

Errors have KataGo's form (`id`, `field`, `error`); a second benchmark while one runs is an
error. Analysis requests are still answered during a benchmark, but they disturb its
measurements.

## Search

- Search threads are started for each search (`std::thread::scope`) rather than kept in a
  pool. Each search starts from a new tree, as the analysis engine does, so tree reuse is
  not ported.
- `lgamma` is computed in closed form, since the search only needs half-integer arguments.
  It may differ from glibc's in the last bit or two.
- When two search seeds are joined, the right one is drawn first, as GCC builds KataGo
  (the C++ standard leaves the order open).

## NN cache

KataGo allocates its whole cache table at start (2^23 slots by default, about 128 MB). kosumi-engine
keeps the same slots, hashing and replacement, but stores only the slots in use, behind one
mutex. Measured with up to 64 search threads, the single mutex did not slow searches.

## CPU

- Mish and SiLU after batch norms are computed with an `exp` in plain arithmetic, Eigen's
  `pexp` polynomial, so that the compiler vectorizes them as Eigen does. Mish is written as
  `x · n / (n + 2)` with `n = eˣ(eˣ + 2)`, the same value as KataGo's
  `x · tanh(log1p(eˣ))` from one `exp`. With the standard library's `exp`, `log1p` and `tanh`
  one value at a time, Mish took 70% of an evaluation of the human model.
- Convolutions follow KataGo's Eigen backend, Winograd tiles included. Matrix products use
  the `gemm` crate, since Eigen cannot be ported.
- The CPU batch size is 1 where KataGo's is 2. With 4 search threads and 4 server threads, a
  batch of 2 left half the cores idle: a batch size of 1 searched about 40% faster
  and used less memory.
- `eigenUseWinograd = false` (a config key KataGo does not have) turns Winograd off. It is
  slower but needs about a third less memory, for small devices.

## OpenCL

- OpenCL is loaded when the engine starts, so that the same build runs where there is none.
- KataGo's kernels are used unchanged, extracted from its source (`tools/extract_opencl_kernels.py`).
  The tuner and its file format (version 13) are the same; it writes progress to standard
  error. One device is used.
- Compute handles are kept in a pool rather than one per server thread; inputs are converted
  from NHWC to NCHW on the CPU.

## CUDA

- KataGo's kernels are extracted unchanged (`tools/extract_cuda_kernels.py`) and built ahead
  of time to PTX with NVRTC (`tools/build_cuda_ptx.py`); the driver compiles the PTX on first
  use. The host side is ported to Rust over `cudarc`.
- cuDNN's SDPA and CUTLASS's fused FFN are C++ templates and cannot be ported; kosumi-engine takes
  KataGo's own `NO_CUDNN_SDPA` and `NO_CUTLASS_FUSED_FFN` paths, as KataGo's MSVC build does.
- **CUDA Graphs.** For each batch size, the second run of the net is recorded as a CUDA Graph
  and later runs replay it. The layers and cuDNN calls are KataGo's; only the launching
  differs. With few search threads, KataGo's CUDA backend spends most of each evaluation on
  the CPU launching kernels; with graphs, b10c128 ran about 4.6 times as fast with 4 threads
  on an RTX 4070 Ti. `KOSUMI_CUDA_NO_GRAPH=1` launches as KataGo does.
- Compute handles are pooled as for OpenCL; inputs are NHWC; `cudaShareModelWeights` is not
  ported.

## TensorRT

- Built as KataGo builds it, through ONNX (the ONNX writer is ported; its output matches
  `katago dumponnx` up to node numbering).
- TensorRT is reached through a small C++ shim and loaded when the engine starts.
- The built engine (plan) is saved and reused by default, as KataGo does only when built with
  `CACHE_TENSORRT_PLAN`; starting with a saved plan takes seconds rather than minutes.
  `KOSUMI_TRT_NO_PLAN_CACHE=1` builds every time. A saved plan that cannot be used (for
  example after a driver change) is rebuilt rather than ending the start.
- `TRTErrorRecorder` is not ported; failures are returned as errors. Only GPU 0 is used.

## Metal

The Metal backend ports Metal Fused, from the `metal-fused` branch of a KataGo fork by the
author of kosumi-engine, and KataGo's own MPSGraph backend. By default it measures both on first
use and keeps the faster; it falls back to wgpu where neither can run. Core ML is not ported.
It has been checked so far only in a CPU emulation of its kernels.

## wgpu

KataGo has no wgpu backend. kosumi-engine's own (Vulkan, DirectX 12, Metal) is for devices with a
GPU but no OpenCL, such as many Android tablets. It is slower than KataGo's OpenCL backend.

## Choosing a backend

KataGo picks one backend when it is built. kosumi-engine can build several into one program and,
with `auto`, takes the first that starts, in this order: CUDA, TensorRT, Metal (Apple),
OpenCL, wgpu, CPU. NVIDIA's libraries are not linked; they are loaded when found (below). If a
process stops while a backend is starting, for example a library crashing, the next start
skips that backend and says so in `StartInfo::skipped_backends`, until the libraries change or
the caller asks to try again.

### NVIDIA runtime

| Backend | Windows | Linux |
|---|---|---|
| TensorRT 10.16 (CUDA 13) | `nvinfer_10.dll`, `nvonnxparser_10.dll` and the rest of TensorRT's `bin` | `libnvinfer.so.10`, `libnvonnxparser.so.10` |
| CUDA 13 cuBLAS | `cublas64_13.dll`, `cublasLt64_13.dll` | `libcublas.so.13`, `libcublasLt.so.13` |
| CUDA 13 NVRTC | `nvrtc64_130_0.dll`, `nvrtc-builtins64_*.dll` | `libnvrtc.so.13`, `libnvrtc-builtins.so.13.*` |
| cuDNN 9 (optional) | `cudnn64_9.dll`, `cudnn_*64_9.dll` | `libcudnn.so.9`, `libcudnn_*.so.9` |

These are the versions of KataGo's newest NVIDIA builds (`trt10.16.1-cuda13.2`,
`cuda13.2-cudnn9.24.0`). CUDA 13 needs driver 580 or later and does not support Maxwell,
Pascal or Volta GPUs; there, `auto` moves on to another backend. The libraries are looked for
in `EngineArgs::nvidia_runtime_dir`, then next to the program, then where the system looks
(`PATH` on Windows, `LD_LIBRARY_PATH` and the default places on Linux). The first TensorRT start
builds an engine for the GPU, which can take a minute or two.

## Other

- Thread stacks are 8 MB, as KataGo's Windows build and server threads have.
- `KOSUMI_NN_PROFILE=1` prints the average time of each step of NN evaluation;
  `KOSUMI_TRT_NO_TF32=1` turns TF32 off in TensorRT, to compare float results with the CPU.

## How kosumi-engine is checked against KataGo

- One evaluation of each network (b10c128, the human SL net, tf3) is compared with GTP
  `kata-raw-nn` and `kata-raw-human-nn` of KataGo's Eigen build, on the same positions and
  symmetry. Allowed differences on the CPU in f32: 1e-4 for the policy and 1e-3 for the other
  outputs (relative, for values larger than 1). GPU backends in fp16 are allowed more, by how far KataGo's own fp16
  backends differ from its CPU.
- The analysis answers are compared with `katago analysis` with one search thread and no
  noise, request by request (`tests/data/analysis/`). Searches with several threads vary from
  run to run in KataGo too; they are compared by how much they vary.
- KataGo's answers were saved once (`tools/capture-*.sh`, `tools/capture-rawnn.py`); `cargo
  test` compares with the saved files and never runs KataGo. The tests need KataGo's networks
  in `reference/model/`: `kata1-b10c128-s1141046784-d204142634.txt.gz`,
  `b18c384nbt-humanv0.bin.gz` and `kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz`.
