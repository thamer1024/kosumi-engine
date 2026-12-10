// Reads one rules text per stdin line and prints KataGo 1.18.1's parse as one JSON line:
// {"input":..., "rules":Rules::toJson()} or {"input":..., "error":message}.
#include "core/global.h"
#include "game/rules.h"
#include "external/nlohmann_json/json.hpp"

#include <iostream>

int main() {
  std::string line;
  while(std::getline(std::cin, line)) {
    nlohmann::json out;
    out["input"] = line;
    try {
      out["rules"] = Rules::parseRules(line).toJson();
    }
    catch(const StringError& e) {
      out["error"] = e.what();
    }
    std::cout << out.dump() << std::endl;
  }
  return 0;
}
