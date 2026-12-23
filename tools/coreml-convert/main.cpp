// Converts a KataGo model to a Core ML model package for the Neural Engine, with KataGo 1.19.0's
// converter and the options of its Metal backend's Neural Engine threads
// (cpp/neuralnet/metalbackend.cpp CoreMLConversion::convertModelToTemp), except a fixed batch of
// one position: each prediction there is of one position (CoreMLComputeHandle.runSingleInference).
//
// Usage: coreml-convert MODEL_FILE OUT_DIR [NN_X NN_Y [exact]]
// Writes OUT_DIR/NAME.NN_XxNN_Y.mlpackage, NAME being the model's internal name, the name under
// which kosumi-engine looks for the compiled model (nn/metal/coreml.rs). With `exact`, the net is
// converted without the mask's work (KataGo's optimize_identity_mask, which it uses with
// requireMaxBoardSize) for boards that all fill it, as NAME.NN_XxNN_Y.exact.mlpackage.

#include <katagocoreml/KataGoConverter.hpp>

#include <exception>
#include <iostream>
#include <string>

namespace {

// The net size when none is given: KataGo's largest board, on which every board up to it runs
// with the mask (the analysis engine's default nnXLen and nnYLen).
constexpr int DEFAULT_NN_LEN = 19;
// One position per prediction, see above.
constexpr int BATCH_SIZE = 1;
// The metadata KataGo writes into the models it converts (metalbackend.cpp).
const char* const MODEL_AUTHOR = "KataGo";
const char* const MODEL_LICENSE = "See original model file for license terms";
// The exit status for a wrong command line.
constexpr int USAGE_ERROR = 2;

int usage() {
  std::cerr << "Usage: coreml-convert MODEL_FILE OUT_DIR [NN_X NN_Y [exact]]" << std::endl;
  return USAGE_ERROR;
}

}  // namespace

int main(int argc, char** argv) {
  if(argc != 3 && argc != 5 && argc != 6)
    return usage();
  // The word that asks for the net without the mask's work.
  const bool exact = argc == 6;
  if(exact && std::string(argv[5]) != "exact")
    return usage();
  const std::string modelPath = argv[1];
  const std::string outDir = argv[2];
  try {
    const int nnX = argc >= 5 ? std::stoi(argv[3]) : DEFAULT_NN_LEN;
    const int nnY = argc >= 5 ? std::stoi(argv[4]) : DEFAULT_NN_LEN;
    const katagocoreml::ModelInfo info = katagocoreml::KataGoConverter::getModelInfo(modelPath);
    const std::string outPath =
      outDir + "/" + info.name + "." + std::to_string(nnX) + "x" + std::to_string(nnY) +
      (exact ? ".exact" : "") + ".mlpackage";

    katagocoreml::ConversionOptions opts;
    opts.board_x_size = nnX;
    opts.board_y_size = nnY;
    opts.compute_precision = "FLOAT16";
    // The analysis engine does not require exact board sizes by default, so the mask stays in
    // the net unless `exact` is asked for.
    opts.optimize_identity_mask = exact;
    opts.min_batch_size = BATCH_SIZE;
    opts.max_batch_size = BATCH_SIZE;
    opts.author = MODEL_AUTHOR;
    opts.license = MODEL_LICENSE;
    katagocoreml::KataGoConverter::convert(modelPath, outPath, opts);
    std::cout << outPath << std::endl;
  }
  catch(const std::exception& e) {
    std::cerr << "coreml-convert: " << e.what() << std::endl;
    return 1;
  }
  return 0;
}
