// Prints KataGo's Rand::nextUInt(n) draws for a string seed.
//   build/cpp-probe-1.19.0/rand_probe SEED N COUNT
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/rand.h"

int main(int argc, char** argv) {
  if(argc != 4) {
    std::fprintf(stderr, "usage: rand_probe SEED N COUNT\n");
    return 2;
  }
  Rand rand{std::string(argv[1])};
  uint32_t n = (uint32_t)std::atoi(argv[2]);
  int count = std::atoi(argv[3]);
  for(int i = 0; i < count; i++)
    std::printf("%u ", rand.nextUInt(n));
  std::printf("\n");
  return 0;
}
