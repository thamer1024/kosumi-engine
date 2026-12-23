# Builds coreml-convert over KataGo 1.19.0's Core ML converter (cpp/external/katagocoreml), read
# from reference/ and built here, so that nothing is written into reference/. Needs AppleClang,
# protobuf, abseil and pkg-config (brew install protobuf abseil pkgconf), as KataGo's Metal build.
cmake_minimum_required(VERSION 3.18)
project(coreml_convert CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# KataGo's Metal build targets macOS 13 (cpp/CMakeLists.txt).
set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0)

set(KATAGO_CPP "${CMAKE_CURRENT_SOURCE_DIR}/../../reference/katago-src/cpp"
  CACHE PATH "KataGo 1.19.0's cpp directory")

# Sets KATAGOCOREML_DEP_LDFLAGS (protobuf and abseil) in this scope.
add_subdirectory("${KATAGO_CPP}/external/katagocoreml" "${CMAKE_CURRENT_BINARY_DIR}/katagocoreml")

add_executable(coreml-convert main.cpp)
target_link_libraries(coreml-convert katagocoreml ${KATAGOCOREML_DEP_LDFLAGS})
