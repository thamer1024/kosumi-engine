// Plays a random game with KataGo 1.19.0's BoardHistory, as history_random does, and prints,
// for every position, the NN input features of NNInputs::fillRowV7 and NNInputs::getHash as
// one JSON line.
//
// Usage: nninputs_random SEED SIZE RULES NUMMOVES PASS_PERCENT PREVENT_ENCORE NNLEN BREAK_KO_PERCENT
//   NNLEN: the net's board length (SIZE up to 19).
//   BREAK_KO_PERCENT: how often a move that only the ko rule forbids is played when there is one.
// Each position uses one of several MiscNNInputParams variants, chosen by its index mod 6,
// so that every input parameter is covered.
#include "core/global.h"
#include "core/rand.h"
#include "game/boardhistory.h"
#include "neuralnet/nninputs.h"
#include "external/nlohmann_json/json.hpp"

#include <iostream>

using json = nlohmann::json;

static MiscNNInputParams variant(int v) {
  MiscNNInputParams p;
  switch(v) {
  case 1: p.conservativePassAndIsRoot = true; break;
  case 2: p.enablePassingHacks = true; p.drawEquivalentWinsForWhite = 0.3; break;
  case 3: p.playoutDoublingAdvantage = -1.5; p.nnPolicyTemperature = 1.2f; break;
  case 4: p.maxHistory = 0; p.policyOptimism = 0.5; p.avoidMYTDaggerHack = true; break;
  case 5:
    p.maxHistory = 2; p.passAliveSuicideRulesOverride = 1; p.excludeTerritoryAdjAtariOverride = 1;
    p.conservativePassAndIsRoot = true; p.drawEquivalentWinsForWhite = 1.0;
    break;
  default: break;
  }
  return p;
}

static json describe(const Board& board, const BoardHistory& hist, int nnLen, int v) {
  Player pla = hist.presumedNextMovePla;
  MiscNNInputParams params = variant(v);
  const int numSpatial = NNInputs::NUM_FEATURES_SPATIAL_V7;
  std::vector<float> rowBin(numSpatial * nnLen * nnLen);
  std::vector<float> rowGlobal(NNInputs::NUM_FEATURES_GLOBAL_V7);
  NNInputs::fillRowV7(board, hist, pla, params, nnLen, nnLen, false, rowBin.data(), rowGlobal.data());
  json ones = json::array();
  json other = json::array();
  for(size_t i = 0; i < rowBin.size(); i++) {
    if(rowBin[i] == 1.0f)
      ones.push_back(i);
    else if(rowBin[i] != 0.0f)
      other.push_back(json::array({i, rowBin[i]}));
  }
  json out;
  out["variant"] = v;
  out["spatialOnes"] = ones;
  out["spatialOther"] = other;
  out["global"] = rowGlobal;
  out["hash"] = NNInputs::getHash(board, hist, pla, params).toString();
  return out;
}

int main(int argc, const char* argv[]) {
  if(argc != 9) {
    std::cerr << "Usage: nninputs_random SEED SIZE RULES NUMMOVES PASS_PERCENT PREVENT_ENCORE NNLEN BREAK_KO_PERCENT" << std::endl;
    return 2;
  }
  Board::initHash();
  Rand rand(argv[1]);
  int size = Global::stringToInt(argv[2]);
  Rules rules = Rules::parseRules(argv[3]);
  int numMoves = Global::stringToInt(argv[4]);
  int passPercent = Global::stringToInt(argv[5]);
  bool preventEncore = Global::stringToInt(argv[6]) != 0;
  int nnLen = Global::stringToInt(argv[7]);
  int breakKoPercent = Global::stringToInt(argv[8]);

  Board board(size, size);
  BoardHistory hist(board, P_BLACK, rules, 0, BoardHistoryModes());
  std::cout << describe(board, hist, nnLen, 0).dump() << std::endl;
  for(int i = 0; i < numMoves && !hist.isGameFinished; i++) {
    Player pla = hist.presumedNextMovePla;
    std::vector<Loc> candidates;
    for(int y = 0; y < size; y++)
      for(int x = 0; x < size; x++) {
        Loc loc = Location::getLoc(x, y, size);
        if(hist.isLegal(board, loc, pla) && !board.isSimpleEye(loc, pla))
          candidates.push_back(loc);
      }
    if(candidates.empty() && (int)rand.nextUInt(100) < 70) {
      for(int y = 0; y < size; y++)
        for(int x = 0; x < size; x++) {
          Loc loc = Location::getLoc(x, y, size);
          if(hist.isLegal(board, loc, pla))
            candidates.push_back(loc);
        }
    }
    if(breakKoPercent > 0 && (int)rand.nextUInt(100) < breakKoPercent) {
      std::vector<Loc> koBreaking;
      for(int y = 0; y < size; y++)
        for(int x = 0; x < size; x++) {
          Loc loc = Location::getLoc(x, y, size);
          if(!hist.isLegal(board, loc, pla) && board.isLegalIgnoringKo(loc, pla, rules.multiStoneSuicideLegal))
            koBreaking.push_back(loc);
        }
      if(!koBreaking.empty())
        candidates = koBreaking;
    }
    Loc loc;
    if(candidates.empty() || (int)rand.nextUInt(100) < passPercent)
      loc = Board::PASS_LOC;
    else
      loc = candidates[rand.nextUInt((uint32_t)candidates.size())];
    hist.makeBoardMoveAssumeLegal(board, loc, pla, NULL, preventEncore);
    json out = describe(board, hist, nnLen, (i + 1) % 6);
    out["move"] = Location::toString(loc, board);
    out["pla"] = PlayerIO::playerToStringShort(pla);
    std::cout << out.dump() << std::endl;
  }
  // After the end, also the position where the game is over, under every variant.
  for(int v = 1; v < 6; v++)
    std::cout << describe(board, hist, nnLen, v).dump() << std::endl;
  return 0;
}
