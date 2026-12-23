// A small C interface to TensorRT for the Rust backend in mod.rs, which TensorRT's C++-only API
// needs. It builds an engine from an ONNX graph and runs it, as KataGo 1.19.0
// cpp/neuralnet/trtbackend.cpp does on its default ONNX path (ComputeHandle and
// NeuralNet::getOutput). The Rust side writes the graph, names the cache files and lays out the
// buffers.
//
// Every function catches its exceptions and reports failures as a message in `err`.
//
// TensorRT's libraries are not linked: the Rust side loads them when the engine starts and
// hands their four C entry points to krs_trt_set_entry, so that the program runs where they are
// not installed and falls back to another backend (DIFFERENCES.md). Everything else in
// TensorRT's API is reached through the objects' virtual functions. The calls below are those
// of TensorRT's inline createInferBuilder, createInferRuntime and nvonnxparser::createParser.

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <random>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// KataGo 1.19.0 builds TensorRT 10.16 networks with the weakly typed API (kFP16, setPrecision,
// kOBEY_PRECISION_CONSTRAINTS, platformHasFastFp16), which TensorRT marks deprecated; this does
// the same, so that the engines match.
#if defined(_MSC_VER)
#pragma warning(disable: 4996)
#else
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

using namespace nvinfer1;

namespace {

void setError(char* err, size_t errLen, const std::string& msg) {
  if(err == nullptr || errLen == 0)
    return;
  size_t n = msg.size() < errLen - 1 ? msg.size() : errLen - 1;
  std::memcpy(err, msg.data(), n);
  err[n] = 0;
}

void cudaCheck(const char* what, cudaError_t e) {
  if(e != cudaSuccess)
    throw std::runtime_error(std::string("TensorRT backend: ") + what + ": " + cudaGetErrorString(e));
}

// KataGo isRecoverableTacticSkipMessage.
bool isRecoverableTacticSkipMessage(const std::string& msg) {
  return msg.find("Skipping tactic") != std::string::npos && msg.find("due to exception") != std::string::npos;
}

// Where the shim's messages go: the Rust side's messages for the caller (`src/messages.rs`),
// never standard error, since the library runs inside an app. Set by krs_trt_set_entry.
void (*g_note)(const char*) = nullptr;

void note(const std::string& line) {
  if(g_note != nullptr)
    g_note(line.c_str());
}

// KataGo TRTLogger at its default level, kERROR, with no log file: KataGo writes errors to
// stderr, here they become messages. KataGo also stops the process on some kernel errors; here
// the failed call reports them instead.
struct Logger : ILogger {
  void log(Severity severity, const char* msg) noexcept override {
    if(severity <= Severity::kERROR && !isRecoverableTacticSkipMessage(msg)) {
      try {
        note(std::string("TensorRT backend: ") + msg);
      } catch(...) {
      }
    }
  }
};

Logger& logger() {
  static Logger l;
  return l;
}

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if(!in)
    return std::string();
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// KataGo writeFileAtomically: a temp name no other call or process takes, then a rename that
// replaces the file (std::filesystem's, which does so on Windows too, unlike std::rename).
void writeFileAtomically(const std::string& path, const void* data, size_t size) {
  static const unsigned long long randBase = std::random_device{}();
  static std::atomic<unsigned long long> counter{0};
  char suffix[64];
  std::snprintf(suffix, sizeof(suffix), ".tmp_%llx_%llu", randBase, counter.fetch_add(1));
  std::string tmpPath = path + suffix;
  std::error_code ec;
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if(out)
      out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    out.close();
    if(!out) {
      std::filesystem::remove(tmpPath, ec);
      throw std::runtime_error("TensorRT backend: failed to write cache temp file " + tmpPath);
    }
  }
  std::filesystem::rename(tmpPath, path, ec);
  if(ec) {
    std::filesystem::remove(tmpPath, ec);
    throw std::runtime_error("TensorRT backend: failed to rename cache temp file " + tmpPath + " to " + path);
  }
}

// TensorRT 10.16 can crash when engines are built at once; KataGo keeps builds one at a time.
std::mutex& tuneMutex() {
  static std::mutex m;
  return m;
}

}  // namespace

struct KrsTrt {
  int gpuIdx = 0;
  int maxBatchSize = 0;
  bool usingFP16 = false;
  std::unique_ptr<IRuntime> runtime;
  std::unique_ptr<ICudaEngine> engine;
  std::unique_ptr<IExecutionContext> exec;
  std::map<std::string, void*> buffers;

  ~KrsTrt() {
    cudaSetDevice(gpuIdx);
    exec.reset();
    engine.reset();
    runtime.reset();
    for(auto& b: buffers)
      cudaFree(b.second);
  }

  void* buffer(const char* name) {
    auto it = buffers.find(name);
    if(it == buffers.end())
      throw std::runtime_error(std::string("TensorRT backend: unknown tensor name ") + name);
    return it->second;
  }
};

/// What the Rust side needs before building: the library's version, the GPU's name, and whether
/// it has fast fp16.
struct KrsTrtProbe {
  int libVersion;
  int headerVersion;
  int computeMajor;
  int hasFastFp16;
  char deviceName[256];
};

/// The engine's sizes.
struct KrsTrtParams {
  int nnXLen;
  int nnYLen;
  int maxBatchSize;
  int numInputChannels;
  int numInputGlobalChannels;
  int numInputMetaChannels;
  int useFP16;
  int disableTF32;
};

// TensorRT's C entry points (NvInferRuntimeBase.h getInferLibVersion, NvInfer.h
// createInferBuilder_INTERNAL, NvInferRuntime.h createInferRuntime_INTERNAL, NvOnnxParser.h
// createNvOnnxParser_INTERNAL).
struct KrsTrtEntry {
  int32_t (*libVersion)();
  void* (*createBuilder)(void* logger, int32_t version);
  void* (*createRuntime)(void* logger, int32_t version);
  void* (*createParser)(void* network, void* logger, int version);
};

namespace {

KrsTrtEntry g_entry = {nullptr, nullptr, nullptr, nullptr};

const KrsTrtEntry& entry() {
  if(g_entry.libVersion == nullptr || g_entry.createBuilder == nullptr || g_entry.createRuntime == nullptr ||
     g_entry.createParser == nullptr)
    throw std::runtime_error("TensorRT backend: TensorRT's libraries are not loaded");
  return g_entry;
}

int32_t libVersion() {
  return entry().libVersion();
}

IBuilder* newBuilder() {
  return static_cast<IBuilder*>(entry().createBuilder(static_cast<ILogger*>(&logger()), NV_TENSORRT_VERSION));
}

IRuntime* newRuntime() {
  return static_cast<IRuntime*>(entry().createRuntime(static_cast<ILogger*>(&logger()), NV_TENSORRT_VERSION));
}

nvonnxparser::IParser* newParser(INetworkDefinition& network) {
  return static_cast<nvonnxparser::IParser*>(
    entry().createParser(&network, static_cast<ILogger*>(&logger()), NV_ONNX_PARSER_VERSION));
}

}  // namespace

extern "C" {

// Sets TensorRT's entry points, which the Rust side has loaded. Called before any other function.
void krs_trt_set_entry(const KrsTrtEntry* e, void (*noteFn)(const char*)) {
  g_entry = *e;
  g_note = noteFn;
}

int krs_trt_probe(int gpuIdx, KrsTrtProbe* out, char* err, size_t errLen) {
  try {
    std::memset(out, 0, sizeof(*out));
    out->libVersion = libVersion();
    out->headerVersion = NV_TENSORRT_VERSION;
    cudaCheck("cudaSetDevice", cudaSetDevice(gpuIdx));
    cudaDeviceProp prop;
    cudaCheck("cudaGetDeviceProperties", cudaGetDeviceProperties(&prop, gpuIdx));
    std::snprintf(out->deviceName, sizeof(out->deviceName), "%s", prop.name);
    out->computeMajor = prop.major;
    auto builder = std::unique_ptr<IBuilder>(newBuilder());
    if(!builder)
      throw std::runtime_error("TensorRT backend: failed to create builder");
    out->hasFastFp16 = builder->platformHasFastFp16() ? 1 : 0;
    return 0;
  } catch(const std::exception& e) {
    setError(err, errLen, e.what());
    return 1;
  } catch(...) {
    setError(err, errLen, "TensorRT backend: unknown exception");
    return 1;
  }
}

// KataGo ComputeHandle::ComputeHandle on the ONNX path. With planCacheFile, as KataGo built with
// CACHE_TENSORRT_PLAN: a serialized engine followed by the model's SHA-256 and planParams is read
// from it and used when both match; otherwise the engine is built and saved there. Without it,
// as KataGo's default: the engine is built each time, with a timing cache. With dumpDebugBasePath,
// KataGo's trtDumpDebugPlanToDir: the graph, the plan and the engine's layers are written to that
// path with `.onnx`, `.plan` and `.engine.json` after it.
KrsTrt* krs_trt_create(
  int gpuIdx,
  const char* onnx,
  size_t onnxLen,
  const char* const* fp32Names,
  size_t numFp32Names,
  const char* const* fp16Names,
  size_t numFp16Names,
  const KrsTrtParams* p,
  const char* timingCacheFile,
  const char* planCacheFile,
  const char* modelSha256,
  const char* planParams,
  const char* dumpDebugBasePath,
  char* err,
  size_t errLen) {
  try {
    const bool dumpDebugPlan = dumpDebugBasePath != nullptr;
    auto dumpDebug = [&](const char* ext, const char* what, const void* data, size_t size) {
      std::string path = std::string(dumpDebugBasePath) + ext;
      std::ofstream out(path, std::ios::out | std::ios::binary);
      out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
      out.close();
      if(!out)
        throw std::runtime_error("TensorRT backend: could not write " + path);
      note(std::string("TensorRT backend: dumped ") + what + " to " + path);
    };
    if(dumpDebugPlan)
      dumpDebug(".onnx", "emitted ONNX", onnx, onnxLen);
    if(libVersion() / 100 != NV_TENSORRT_VERSION / 100)
      throw std::runtime_error("TensorRT backend: detected incompatible version of TensorRT library");
    cudaCheck("cudaSetDevice", cudaSetDevice(gpuIdx));
    cudaDeviceProp prop;
    cudaCheck("cudaGetDeviceProperties", cudaGetDeviceProperties(&prop, gpuIdx));

    auto builder = std::unique_ptr<IBuilder>(newBuilder());
    if(!builder)
      throw std::runtime_error("TensorRT backend: failed to create builder");
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if(!config)
      throw std::runtime_error("TensorRT backend: failed to create builder config");
    if(p->useFP16)
      config->setFlag(BuilderFlag::kFP16);
    // Not in KataGo, which leaves TF32 on: only to check the rest against f32 references.
    if(p->disableTF32)
      config->clearFlag(BuilderFlag::kTF32);

    auto network = std::unique_ptr<INetworkDefinition>(
      builder->createNetworkV2(1U << static_cast<int>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
    if(!network)
      throw std::runtime_error("TensorRT backend: failed to create network definition");
    auto profile = builder->createOptimizationProfile();
    if(!profile)
      throw std::runtime_error("TensorRT backend: failed to create optimization profile");

    // The parser may read the bytes until the engine is built, so both live to the end.
    auto parser = std::unique_ptr<nvonnxparser::IParser>(newParser(*network));
    if(!parser)
      throw std::runtime_error("TensorRT backend: failed to create ONNX parser");
    if(!parser->parse(onnx, onnxLen)) {
      std::string msg = "TensorRT backend: failed to parse emitted ONNX model:";
      for(int i = 0; i < parser->getNbErrors(); i++)
        msg += "\n  " + std::string(parser->getError(i)->desc());
      throw std::runtime_error(msg);
    }

    // Linear f32 outputs, which the copies back assume.
    for(int i = 0; i < network->getNbOutputs(); i++) {
      ITensor* out = network->getOutput(i);
      out->setType(DataType::kFLOAT);
      out->setAllowedFormats(1U << static_cast<int>(TensorFormat::kLINEAR));
    }

    std::set<std::string> names;
    for(size_t i = 0; i < numFp32Names; i++)
      names.insert(fp32Names[i]);
    int pinned = 0;
    for(int i = 0; i < network->getNbLayers(); i++) {
      ILayer* layer = network->getLayer(i);
      const char* name = layer->getName();
      if(name != nullptr && names.count(name)) {
        layer->setPrecision(DataType::kFLOAT);
        for(int o = 0; o < layer->getNbOutputs(); o++)
          layer->setOutputType(o, DataType::kFLOAT);
        pinned++;
      }
    }
    if(p->useFP16 && pinned == 0 && !names.empty())
      throw std::runtime_error(
        "TensorRT backend: none of the layers that must run in FP32 could be matched in the network. "
        "This is a bug; running with useFP16 = false avoids it.");

    // Not in KataGo, which leaves these to TensorRT: in an fp16 engine, the nodes that multiply
    // an activation by the mask run in fp16. Left to its timings, TensorRT 10.16 often runs them
    // in fp32 between fp16 convolutions, with a conversion before and after each, and the engine
    // is then about 40% slower at small batches; which it picks differs from build to build, and
    // the timing cache and the saved plan keep the pick (DIFFERENCES.md). The mask is 0 or 1 and
    // the activations it multiplies come from fp16 layers, so the values are those of the engine
    // TensorRT builds when it picks fp16 itself.
    if(p->useFP16) {
      std::set<std::string> maskNames;
      for(size_t i = 0; i < numFp16Names; i++)
        maskNames.insert(fp16Names[i]);
      for(int i = 0; i < network->getNbLayers(); i++) {
        ILayer* layer = network->getLayer(i);
        const char* name = layer->getName();
        if(name != nullptr && maskNames.count(name) && !names.count(name))
          layer->setPrecision(DataType::kHALF);
      }
    }

    const int b = p->maxBatchSize;
    auto setProfile = [&](const char* name, Dims4 minDims, Dims4 maxDims) {
      profile->setDimensions(name, OptProfileSelector::kMIN, minDims);
      profile->setDimensions(name, OptProfileSelector::kOPT, maxDims);
      profile->setDimensions(name, OptProfileSelector::kMAX, maxDims);
    };
    setProfile("InputMask", Dims4(1, 1, p->nnYLen, p->nnXLen), Dims4(b, 1, p->nnYLen, p->nnXLen));
    setProfile(
      "InputSpatial",
      Dims4(1, p->numInputChannels, p->nnYLen, p->nnXLen),
      Dims4(b, p->numInputChannels, p->nnYLen, p->nnXLen));
    setProfile("InputGlobal", Dims4(1, p->numInputGlobalChannels, 1, 1), Dims4(b, p->numInputGlobalChannels, 1, 1));
    if(p->numInputMetaChannels > 0)
      setProfile("InputMeta", Dims4(1, p->numInputMetaChannels, 1, 1), Dims4(b, p->numInputMetaChannels, 1, 1));
    config->addOptimizationProfile(profile);
    config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
    if(prop.major >= 8) {
      // KataGo: avoids tactics with shape switching overhead.
      config->setTacticSources(1U << static_cast<uint32_t>(TacticSource::kJIT_CONVOLUTIONS));
      config->setBuilderOptimizationLevel(2);
    }
    // KataGo: detailed profiling, so that the engine inspector reports each layer's precision,
    // format and tactic.
    if(dumpDebugPlan)
      config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);
    config->setProfileStream(cudaStreamLegacy);

    // Builds the engine, saves the timing cache, and saves the plan with planCacheFile. Called
    // under the lock below.
    auto buildPlan = [&]() {
      std::unique_ptr<IHostMemory> planBuffer;
      std::string blob = readFile(timingCacheFile);
      auto timingCache = std::unique_ptr<ITimingCache>(config->createTimingCache(blob.data(), blob.size()));
      bool invalid = !config->setTimingCache(*timingCache, false);
      if(invalid) {
        timingCache.reset(config->createTimingCache(nullptr, 0));
        config->setTimingCache(*timingCache, false);
      }
      planBuffer.reset(builder->buildSerializedNetwork(*network, *config));
      if(!planBuffer)
        throw std::runtime_error("TensorRT backend: failed to create plan");
      // KataGo: written back after every build, since nets of the same model version share the file,
      // and a corrupt one loads as an empty cache. It only speeds up later builds, so one that cannot
      // be saved is not fatal.
      try {
        auto serialized = std::unique_ptr<IHostMemory>(config->getTimingCache()->serialize());
        if(!serialized)
          throw std::runtime_error("TensorRT backend: failed to serialize the timing cache");
        writeFileAtomically(timingCacheFile, serialized->data(), serialized->size());
      } catch(const std::exception& e) {
        note(std::string("Warning: could not save the timing cache: ") + e.what());
      }
      std::string plan(static_cast<const char*>(planBuffer->data()), planBuffer->size());
      if(planCacheFile != nullptr) {
        // Not in KataGo, which fails here: the engine is built, so a plan that cannot be saved
        // (another process holding the file open, on Windows) only costs the next start.
        try {
          std::string saved = plan + modelSha256 + planParams;
          writeFileAtomically(planCacheFile, saved.data(), saved.size());
        } catch(const std::exception& e) {
          note(e.what());
        }
      }
      return plan;
    };

    // Under the lock, so that an engine another thread is building is waited for and then read.
    std::string plan;
    bool fromCache = false;
    {
      std::lock_guard<std::mutex> lock(tuneMutex());
      if(planCacheFile != nullptr) {
        // KataGo: the plan, then the model's hash (64 hex digits), then the parameters.
        std::string sha = modelSha256;
        std::string params = planParams;
        plan = readFile(planCacheFile);
        if(plan.size() < 64 + params.size() || plan.substr(plan.size() - params.size()) != params ||
           plan.substr(plan.size() - 64 - params.size(), 64) != sha)
          plan.clear();
        else {
          plan.erase(plan.size() - 64 - params.size());
          fromCache = true;
        }
      }
      if(plan.empty())
        plan = buildPlan();
    }
    if(dumpDebugPlan)
      dumpDebug(".plan", "serialized plan", plan.data(), plan.size());

    auto h = std::make_unique<KrsTrt>();
    h->gpuIdx = gpuIdx;
    h->maxBatchSize = b;
    h->usingFP16 = p->useFP16 != 0;
    h->runtime.reset(newRuntime());
    if(!h->runtime)
      throw std::runtime_error("TensorRT backend: failed to create runtime");
    auto load = [&]() {
      h->exec.reset();
      h->engine.reset(h->runtime->deserializeCudaEngine(plan.data(), plan.size()));
      if(h->engine)
        h->exec.reset(h->engine->createExecutionContext());
      return h->exec != nullptr;
    };
    // Not in KataGo, which saves plans only when built with CACHE_TENSORRT_PLAN and then stops
    // here: a saved plan can be unusable though its key matches, for example one built under
    // another NVIDIA_TF32_OVERRIDE (TensorRT's Myelin refuses it) or another driver. The engine
    // is then built again and its plan saved over the old one (DIFFERENCES.md).
    if(!load() && fromCache) {
      note(std::string("TensorRT backend: the saved plan ") + planCacheFile +
           " could not be used, building the engine again");
      {
        std::lock_guard<std::mutex> lock(tuneMutex());
        plan = buildPlan();
      }
      load();
    }
    if(!h->engine)
      throw std::runtime_error("TensorRT backend: failed to create cuda engine");
    if(!h->exec)
      throw std::runtime_error("TensorRT backend: failed to create execution context");
    // KataGo: the built engine's layers as JSON, which shows what fused, each tensor's format
    // and type, and where the reformats and casts sit.
    if(dumpDebugPlan) {
      auto inspector = std::unique_ptr<IEngineInspector>(h->engine->createEngineInspector());
      if(inspector) {
        const char* info = inspector->getEngineInformation(LayerInformationFormat::kJSON);
        std::string text = info != nullptr ? info : "";
        dumpDebug(".engine.json", "engine layer info", text.data(), text.size());
      }
    }
    for(int i = 0; i < h->engine->getNbIOTensors(); i++) {
      const char* name = h->engine->getIOTensorName(i);
      Dims dims = h->engine->getTensorShape(name);
      size_t bytes = static_cast<size_t>(b) * sizeof(float);
      for(int d = 1; d < dims.nbDims; d++)
        bytes *= static_cast<size_t>(dims.d[d]);
      void* buf = nullptr;
      cudaCheck("cudaMalloc", cudaMalloc(&buf, bytes));
      h->buffers.emplace(name, buf);
      if(!h->exec->setTensorAddress(name, buf))
        throw std::runtime_error(std::string("TensorRT backend: failed to set the address of tensor ") + name);
    }
    if(!h->exec->setOptimizationProfileAsync(0, cudaStreamPerThread))
      throw std::runtime_error("TensorRT backend: failed to set the optimization profile");
    cudaStreamSynchronize(cudaStreamPerThread);
    return h.release();
  } catch(const std::exception& e) {
    setError(err, errLen, e.what());
    return nullptr;
  } catch(...) {
    setError(err, errLen, "TensorRT backend: unknown exception");
    return nullptr;
  }
}

// The elements per row of an I/O tensor, or -1 if there is none of that name.
long long krs_trt_row_elts(KrsTrt* h, const char* name) {
  Dims dims = h->engine->getTensorShape(name);
  if(dims.nbDims < 1)
    return -1;
  long long n = 1;
  for(int d = 1; d < dims.nbDims; d++)
    n *= dims.d[d];
  return n;
}

// KataGo NeuralNet::getOutput, from the copies in to the copies out. Inputs are NCHW; `meta` may
// be null for a net without metadata inputs. Outputs are as the graph gives them, NCHW.
int krs_trt_run(
  KrsTrt* h,
  int batch,
  const float* mask,
  const float* spatial,
  const float* global,
  const float* meta,
  float* policy,
  float* policyPass,
  float* value,
  float* scoreValue,
  float* ownership,
  double* times,
  char* err,
  size_t errLen) {
  try {
    // With `times` (KOSUMI_NN_PROFILE, not in KataGo): the milliseconds of copying the inputs,
    // setting the shapes and enqueueing, waiting for the GPU, and copying the outputs. Waiting
    // for the GPU apart adds one synchronization.
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    if(batch < 1 || batch > h->maxBatchSize)
      throw std::runtime_error("TensorRT backend: batch size out of range");
    cudaCheck("cudaSetDevice", cudaSetDevice(h->gpuIdx));
    auto rowBytes = [&](const char* name) {
      long long n = krs_trt_row_elts(h, name);
      if(n < 0)
        throw std::runtime_error(std::string("TensorRT backend: unknown tensor name ") + name);
      return static_cast<size_t>(n) * sizeof(float) * static_cast<size_t>(batch);
    };
    // As KataGo: the inputs copied on the default stream, the engine run on the thread's
    // stream (which waits for the default stream), and the outputs copied back synchronously.
    auto in = [&](const char* name, const float* src) {
      cudaCheck("cudaMemcpyAsync", cudaMemcpyAsync(h->buffer(name), src, rowBytes(name), cudaMemcpyHostToDevice));
    };
    in("InputMask", mask);
    in("InputSpatial", spatial);
    in("InputGlobal", global);
    if(meta != nullptr)
      in("InputMeta", meta);
    auto shape = [&](const char* name) {
      Dims dims = h->engine->getTensorShape(name);
      dims.d[0] = batch;
      if(!h->exec->setInputShape(name, dims))
        throw std::runtime_error(std::string("TensorRT backend: failed to set the shape of ") + name);
    };
    auto t1 = Clock::now();
    shape("InputMask");
    shape("InputSpatial");
    shape("InputGlobal");
    if(meta != nullptr)
      shape("InputMeta");
    if(!h->exec->enqueueV3(cudaStreamPerThread))
      throw std::runtime_error("TensorRT backend: failed to run the engine");
    auto t2 = Clock::now();
    if(times != nullptr)
      cudaCheck("cudaStreamSynchronize", cudaStreamSynchronize(cudaStreamPerThread));
    auto t3 = Clock::now();
    auto out = [&](const char* name, float* dst) {
      cudaCheck("cudaMemcpy", cudaMemcpy(dst, h->buffer(name), rowBytes(name), cudaMemcpyDeviceToHost));
    };
    out("OutputPolicyPass", policyPass);
    out("OutputPolicy", policy);
    out("OutputValue", value);
    out("OutputScoreValue", scoreValue);
    out("OutputOwnership", ownership);
    if(times != nullptr) {
      auto t4 = Clock::now();
      auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      times[0] = ms(t0, t1);
      times[1] = ms(t1, t2);
      times[2] = ms(t2, t3);
      times[3] = ms(t3, t4);
    }
    return 0;
  } catch(const std::exception& e) {
    setError(err, errLen, e.what());
    return 1;
  } catch(...) {
    setError(err, errLen, "TensorRT backend: unknown exception");
    return 1;
  }
}

int krs_trt_using_fp16(const KrsTrt* h) {
  return h->usingFP16 ? 1 : 0;
}

void krs_trt_destroy(KrsTrt* h) {
  delete h;
}

}  // extern "C"
