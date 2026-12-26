# Differences from KataGo

kosumi-engine ports KataGo v1.19.0 (commit c246917) as closely as it can: functions, data
layout, threads, the order of floating-point operations and GPU kernels follow KataGo's C++,
and comments name the KataGo source each part comes from. This file lists where kosumi-engine is
not the same, and why. "KataGo" below means KataGo v1.19.0.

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
- **Settings measured for the machine.** Settings that a measurement saved for this machine and
  the main model (`homeDataDir/kosumi/tuning/`, a KataGo config file whose comments say what was
  measured and on what) are layered at start between the config files and `-override-config`:
  they replace an app's template config but not what the app overrides. A file measured on
  another machine, OS, engine version, model or backend is left unused. `StartInfo::tuning`
  says whether they are in use (`saved`, `none`, `stale`). KataGo's `benchmark -tune` and
  `genconfig` leave the numbers to be copied into a config. Two keys of their own may appear
  there: `nnBackend`, the backend `auto` tries first, and `metalUseFused`, Metal Fused or
  KataGo's MPSGraph net (as `MF_ENGINE` `on` and `off`, which come first).
- **`EngineArgs::home_data_dir`** names the folder for the engine's data (TensorRT plans and
  timing caches, OpenCL tuning, the record of backend starts, Metal's choice of net). It
  replaces the config's `homeDataDir`; without either, KataGo's default (`KataGoData` beside
  the program on Windows, `~/.katago` elsewhere).
- **Errors.** A line that is not JSON gets KataGo's message frame, but the parser's own words
  differ (serde_json, not nlohmann::json). Bytes that are not UTF-8 are replaced rather than
  rejected. The integer `-0` is read as the float `-0.0`, so an integer field refuses it. A
  failing network evaluation is returned as an error rather than ending the process. A human
  model without an initialized `humanSLProfile` gives KataGo's message as an error answer.
- **Panics.** Where an exception on one of KataGo's threads ends the program, a panic while a
  request is analyzed, in the search or in the net, is answered with an error for that request's
  `id` (`the analysis panicked: ...`, `the net's evaluation panicked: ...`), and so is one in a
  benchmark. The next request is searched anew, on a net made anew if it was the net that
  panicked; while the net keeps failing, every request that needs it gets an error. The panic hook
  is called as usual. This needs `panic = "unwind"`, Rust's default, in the app's build.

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
| `tune` | `"threads"`, as KataGo; `"all"`, the configurations first (below). Not in KataGo | `"threads"` |
| `save` | with `tune: "all"`, keep the result for the next start. Not in KataGo | `false` |
| `maxSeconds` | the time `tune: "all"` should stay within, from 10. Not in KataGo | 600 |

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

With `tune: "all"`, which KataGo has no counterpart of, the benchmark first compares the
configurations this machine can run the model with: each backend built in (with `auto`; only
the one asked for otherwise, and not one that stopped the process before, nor one whose device is
only the CPU) on one and two server threads; on Metal, the Neural Engine's net (convolutional
nets compiled for it) on one and two threads, on a Mac also beside the GPU's, and Metal Fused's and KataGo's MPSGraph nets on
one and two; the CPU as configured. Each runs twice, in the order A B C ... C B A, after two
seconds of untimed search, on KataGo's built-in positions at 500 visits and the config's search
threads, and the slower run counts, since a GPU's clock may drop in one run and not the other.
The fastest is chosen, or of those within 5% of it the one known to hold least memory: the
CPU, the Neural Engine alone, a GPU alone, then a GPU beside the Neural Engine on one and on two
threads (measured outside the engine; inside it, the memory a dropped net gives back does not
show, as Metal and Core ML keep it). Its search threads are then searched as
with `tune: "threads"`, with as many positions as fit `maxSeconds`. Each configuration gets an
equal share of the time left and as many positions (up to 10) as its own speed allows in it, and
a search that would run past its share is cut short, its speed being of the visits it did; once
the time is used up, the configurations still to come are `skipped`. Making a net cannot be cut
short, so a backend that takes minutes to build one (TensorRT) may still run past `maxSeconds`.
A backend that the engine did not start on is noted while its net is made as at a start
("Choosing a backend" below), so that one that stops the process is not tried again.
Answers during it add
`tune`, `stage` (`configs`, then `threads`), `step`, `steps`, `measuring`, `elapsedSeconds`,
`estimatedSecondsLeft`, `configs[]` (each configuration's `name`, `backend`, `device`, `runs`,
`visitsPerSecond`, `secondsPerPosition`, or `skipped` with why) and, after each
position, `current`. The last answer adds `chosen` and puts in `recommended` every key to set,
in KataGo's names where KataGo has one (`nnBackend`, `numNNServerThreadsPerModel`,
`metalDeviceToUseThread<N>`, `metalUseFused`, `numSearchThreadsPerAnalysisThread`, and
`nnMaxBatchSize`, or `numEigenThreadsPerModel` on the CPU). With `save`, they are written for
the next start as described under "Settings measured for the machine", the file's path is in
`saved` (or why not, in `saveError`), and the running engine keeps its settings.

## Search

- Each search starts from a new tree, as the analysis engine does, so tree reuse is not
  ported. The search threads are kept between searches and each analysis thread keeps its
  search, as in KataGo; `AsyncBot`'s own thread is not ported, so the analysis thread itself
  is search thread 0.
- `lgamma` is computed in closed form, since the search only needs half-integer arguments.
  It may differ from glibc's in the last bit or two.
- When two search seeds are joined, the right one is drawn first, as GCC builds KataGo
  (the C++ standard leaves the order open).

## NN cache

KataGo allocates its whole cache table at start (2^23 slots by default, about 128 MB). kosumi-engine
keeps the same buckets of eight, hashing and replacement of the least recently used, but stores
only the buckets in use, behind one mutex. Measured with up to 64 search threads, the single mutex did not slow searches.

## CPU

- The kernels follow KataGo 1.19.0's `eigenkernels.h`: packed weights, Winograd tiles,
  activations, pooling, RMSNorm and attention. KataGo fixes the instruction set when it is
  built; kosumi-engine chooses AVX2 with FMA or SSE2 when it runs on x86-64, so that one build
  works on every machine. NEON is used on 64-bit ARM. There is no AVX-512 version.
- The approximate `exp` of KataGo's vectorized Mish and SiLU is used for every value, also where
  fewer are left than fill a vector and in the small layers of the heads, where KataGo calls an
  exact one. The results differ by rounding only.
- `NNEvaluator` can hold the weights in 16 bits (`WeightPrecision::F16`), which KataGo's Eigen
  backend cannot. They are widened to 32 bits for each multiply. The engine always uses 32.
- The CPU batch size is 1 where KataGo's is 2. With 4 search threads and 4 server threads, a
  batch of 2 left half the cores idle: a batch size of 1 searched about 40% faster
  and used less memory. With the kernels of KataGo 1.19.0 the gap is about the same (one query
  of 1500 visits: 3.4 s against 4.6 s).
- `eigenUseWinograd = false` (a config key KataGo does not have) turns Winograd off. It is
  much slower but needs about a third less memory, for small devices.

## OpenCL

- OpenCL is loaded when the engine starts, so that the same build runs where there is none.
- KataGo's kernels are used unchanged, extracted from its source (`tools/extract_opencl_kernels.py`).
  The tuner and its file format (version 13) are the same; it writes progress to standard
  error. One device is used.
- Inputs are converted from NHWC to NCHW on the CPU.
- The work buffers start as zeros, as in KataGo, but the device writes them
  (`clEnqueueFillBuffer`) rather than copying zeros from the computer's memory.

## CUDA

- KataGo's kernels are extracted unchanged (`tools/extract_cuda_kernels.py`) and built ahead
  of time to PTX with NVRTC (`tools/build_cuda_ptx.py`); the driver compiles the PTX on first
  use. The host side is ported to Rust over `cudarc`.
- cuDNN's SDPA and CUTLASS's fused FFN are C++ templates and cannot be ported; kosumi-engine takes
  KataGo's own `NO_CUDNN_SDPA` and `NO_CUTLASS_FUSED_FFN` paths, as KataGo's MSVC build does.
- **CUDA Graphs.** For each batch size, the second run of the net is recorded as a CUDA Graph
  and later runs replay it, as KataGo does since v1.19.0, with its `cudaUseCudaGraphs` and its
  default of not using them on the RTX 30 series. KataGo uses them in FP16 only; kosumi-engine
  also in FP32, where the launches cost as much. The stream is captured in the thread-local
  mode, where KataGo's is relaxed, and a run that asks for memory while it is recorded fails
  and runs directly instead.
- Inputs are NHWC; `cudaShareModelWeights` is not ported.

## TensorRT

- Built as KataGo builds it, through ONNX (the ONNX writer is ported; its output matches
  `katago dumponnx` up to node numbering).
- TensorRT is reached through a small C++ shim and loaded when the engine starts.
- The built engine (plan) is saved and reused by default, as KataGo does only when built with
  `CACHE_TENSORRT_PLAN`; starting with a saved plan takes seconds rather than minutes.
  `KOSUMI_TRT_NO_PLAN_CACHE=1` builds every time. A saved plan that cannot be used (for
  example after a driver change) is rebuilt rather than ending the start, and so is one from a
  version that wrote the graph differently.
- In an fp16 engine, the nodes that multiply an activation by the board mask are fixed to
  fp16. KataGo leaves their precision to TensorRT, which, from its timings, often runs them in
  fp32 between fp16 convolutions, with a conversion before and after each; the engine is then
  about 40% slower at small batches (b10c128, 4 search threads). Which one TensorRT 10.16
  builds differs from build to build, for KataGo too, and the timing cache keeps the pick. The
  mask is 0 or 1, so the values are those of the engine TensorRT builds when it picks fp16
  itself. The timing cache of an fp16 engine has `_maskfp16v2` at the end of its file name,
  so that one written before this is not read: built with it, the engine stays about 20%
  slower, though the nodes are fixed. Plans saved before this, or with such a timing cache,
  are built again once.
- `TRTErrorRecorder` is not ported; failures are returned as errors. Only GPU 0 is used.

## Metal

The Metal backend ports Metal Fused, from the `metal-fused` branch of a KataGo fork by the
author of kosumi-engine, and KataGo's own MPSGraph backend. By default it does not measure and
the GPU runs MPSGraph, on two server threads on a Mac where KataGo's default is one: one thread's
small batches can leave an M5's GPU at its lowest clock, and two ran every net measured there
faster than Metal Fused, in less memory. `MF_ENGINE=measure` measures both on first use and
keeps Metal Fused only if it is at least 10% faster, as the branch does; `on` and `off`, or the
config's `metalUseFused`, force one net. It falls back to the other net, then to
wgpu, where the chosen one cannot run.

KataGo's Neural Engine threads (Core ML, `metalDeviceToUseThread<N> = 100`) are ported, and
run by default: a convolutional net runs on the Neural Engine where the folder named by the
config's `coremlModelDir` (not a KataGo key), or else by `KOSUMI_COREML_DIR`, holds it compiled
for Core ML; otherwise, and for transformer nets, which KataGo's converter keeps partly off the
Neural Engine, the GPU's net runs as above. `MF_ENGINE=ane` asks for the Neural Engine whatever
the net. KataGo runs the GPU unless the config names Neural Engine threads, and converts the
model to Core ML each time it starts; here the model is converted and compiled ahead of time
with KataGo's converter (`tools/coreml-convert`) and the engine loads the compiled model.
The converted nets are not included (README.md, "Building"). On the Neural Engine,
`numNNServerThreadsPerModel` defaults to 2, where KataGo's default is 1: two gave b10c128 about
27% more visits per second on an M5 Mac without more memory. The model takes one position per
prediction, where KataGo's takes batches up to the max batch size but is also given one position
at a time; a server thread predicts its batch's positions in turn, where KataGo predicts them at
once. As in KataGo, `metalDeviceToUseThread<N>` (0 for the GPU, 100 for the Neural Engine) puts
each server thread on a device, so that both can run one model; here only on macOS: on iOS
mixing them is refused, to keep within the device's memory. The GPU's threads run the net the
GPU would run by default (Metal Fused or MPSGraph), or the one `metalUseFused` names. The
MPSGraph net's server threads share one graph, each with a command queue of its own, and lock
the graph only while a batch is encoded, so that the GPU runs their batches at once; KataGo
builds a graph and a queue for each server thread. With `requireMaxBoardSize = true` the MPSGraph
net is built without the mask's work and the Neural Engine runs the model converted without it
(`NAME.19x19.exact.mlmodelc`, `tools/coreml-convert/convert.sh -e`) where `coremlModelDir` holds
one, else the model with the mask, as KataGo's `optimizeIdentityMask`; a board that does not
fill the net is then refused in every batch, where KataGo checks the first. Metal Fused keeps
the mask. Comparing configurations with `tune: "all"` measures the nets with the mask unless the
config asks otherwise, since that is how the engine then runs them. Where the config names neither
`numNNServerThreadsPerModel` nor `metalDeviceToUseThread0`, a Mac with at least 16 GB of memory
runs a net it would run on the Neural Engine on four server threads, two on the GPU and two on
the Neural Engine, about 1.25 to 1.4 times the Neural Engine's alone on an M5 for about 0.8 to
0.9 GB more memory; KataGo never mixes them unless the config says so.

A net's header in place of the model file is this engine's own: `kosumi-engine net-header -model
FILE -output DIR` writes `NAME.kosumi-net.json` (the model's internal name, version, input and
output sizes, output multipliers and SHA-256, without its weights), and `-model` or
`-human-model` takes that file. Such a net runs only on the Neural Engine, from the model
compiled for Core ML, so a device that runs nothing else need not hold or read the model file;
on any other backend, with a server thread on the GPU, or without the compiled model, the engine
does not start and says why. `tools/coreml-convert/convert.sh` writes the header beside each
compiled model. KataGo always reads the model file.

The MPSGraph net computes its trunk in fp16, as KataGo's, and in fp32 with `useFP16 = false`. It
also uses fp32 on a system too old to be told to keep the graph on the GPU, because fp16 may then
move to the Neural Engine and lose accuracy. A choice between both nets saved by an earlier version
of kosumi-engine, whose MPSGraph net was in fp32, is measured again. An error from the GPU is
returned as an error, where KataGo ends the process.

With `metalPadBatch` (lightvector/KataGo#1270): MPSGraph builds an executable the first time it
runs at each batch size, which stalls every search thread (about 0.4 s for b10c128 on an M5 Mac),
so by default the MPSGraph net runs every batch at the max batch size, the extra rows copying the
first, and that size defaults to about half the evaluations expected at once. `metalPadBatch =
false` keeps batches dynamic; with `auto` (the default) a config that sets `nnMaxBatchSize` keeps
them dynamic too.

On the iOS simulator neither net runs (Metal Fused finds no usable kernel, MPSGraph aborts the
process), nor does wgpu (wgpu-hal's render ICB probe aborts there), so Metal reports why and
fails to start.

## wgpu

KataGo has no wgpu backend. kosumi-engine's own (Vulkan, DirectX 12, Metal) is for devices with a
GPU but no OpenCL, such as many Android tablets. It is slower than KataGo's OpenCL backend.

## Choosing a backend

KataGo picks one backend when it is built. kosumi-engine can build several into one program and,
with `auto`, takes the first that starts, in this order: CUDA, TensorRT, Metal (Apple),
OpenCL, wgpu, CPU. OpenCL is passed over when its only devices are CPUs, and wgpu when its GPU is
a program on the CPU, because the CPU backend is many times faster there; naming the backend, or
`openclDeviceToUse`, still runs them. NVIDIA's libraries are not linked; they are loaded when
found (below). If a process stops while a backend is starting, for example a library crashing,
the next start skips that backend and says so in `StartInfo::skipped_backends`, until the libraries change or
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
