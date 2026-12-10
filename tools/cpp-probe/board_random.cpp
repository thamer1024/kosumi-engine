// Plays a random game with KataGo 1.18.1's Board and prints, after every move, the board state
// and the results of the board's analysis functions as one JSON line.
//
// Usage: board_random SEED XSIZE YSIZE NUMMOVES MULTI_STONE_SUICIDE(0|1)
//
// Moves are drawn with KataGo's Rand(SEED) uniformly from the legal moves that do not fill
// the mover's own simple eye; the game passes when there is none. The comparison only needs
// the moves played, which are printed, not the way they were drawn.
#include "core/global.h"
#include "core/rand.h"
#include "game/board.h"
#include "external/nlohmann_json/json.hpp"

#include <iostream>

using json = nlohmann::json;

static std::string colorMapString(const Board& board, const Color* area) {
  std::string s;
  for(int y = 0; y < board.y_size; y++) {
    for(int x = 0; x < board.x_size; x++)
      s += PlayerIO::colorToChar(area[Location::getLoc(x, y, board.x_size)]);
    s += '|';
  }
  return s;
}

static json describe(const Board& board0, Loc lastMove, bool suicide) {
  json out;
  out["board"] = Board::toStringSimple(board0, '|');
  out["hash"] = board0.pos_hash.toString();
  out["sitHashW"] = board0.getSitHashWithSimpleKo(P_WHITE).toString();
  out["ko"] = Location::toString(board0.ko_loc, board0);
  out["capB"] = board0.numBlackCaptures;
  out["capW"] = board0.numWhiteCaptures;
  std::string legalB, legalW, eyeB, eyeW, libsAfter;
  for(int y = 0; y < board0.y_size; y++) {
    for(int x = 0; x < board0.x_size; x++) {
      Loc loc = Location::getLoc(x, y, board0.x_size);
      legalB += board0.isLegal(loc, P_BLACK, suicide) ? '1' : '0';
      legalW += board0.isLegal(loc, P_WHITE, suicide) ? '1' : '0';
      eyeB += board0.isSimpleEye(loc, P_BLACK) ? '1' : '0';
      eyeW += board0.isSimpleEye(loc, P_WHITE) ? '1' : '0';
      libsAfter += board0.colors[loc] == C_EMPTY ? (char)('0' + board0.getNumLibertiesAfterPlay(loc, P_BLACK, 9)) : '-';
    }
  }
  out["legalB"] = legalB;
  out["legalW"] = legalW;
  out["eyeB"] = eyeB;
  out["eyeW"] = eyeW;
  out["libsAfterB"] = libsAfter;

  // Ladder searches, in location order, on one copy of the board as the searches reorder chains.
  Board board(board0);
  json ladders = json::object();
  std::vector<Loc> buf;
  std::vector<Loc> working;
  for(int y = 0; y < board.y_size; y++) {
    for(int x = 0; x < board.x_size; x++) {
      Loc loc = Location::getLoc(x, y, board.x_size);
      if(board.colors[loc] != C_BLACK && board.colors[loc] != C_WHITE)
        continue;
      int libs = board.getNumLiberties(loc);
      if(libs == 1)
        ladders[Location::toString(loc, board)] = board.searchIsLadderCaptured(loc, true, buf);
      else if(libs == 2) {
        json moves = json::array();
        if(board.searchIsLadderCapturedAttackerFirst2Libs(loc, buf, working))
          for(Loc m : working)
            moves.push_back(Location::toString(m, board));
        ladders[Location::toString(loc, board)] = moves;
      }
    }
  }
  out["ladders"] = ladders;

  json areas = json::array();
  const bool flags[4][3] = {{false, false, false}, {true, true, true}, {false, true, false}, {false, false, true}};
  for(const auto& f : flags) {
    Color area[Board::MAX_ARR_SIZE];
    board0.calculateArea(area, f[0], f[1], f[2], suicide);
    areas.push_back(colorMapString(board0, area));
  }
  out["areas"] = areas;

  json indep = json::array();
  const bool iflags[4][3] = {{true, true, false}, {true, true, true}, {false, true, false}, {true, false, true}};
  for(const auto& f : iflags) {
    Color area[Board::MAX_ARR_SIZE];
    int count = 0;
    board0.calculateIndependentLifeArea(area, count, f[0], f[1], f[2], suicide);
    indep.push_back(colorMapString(board0, area) + std::to_string(count));
  }
  out["indep"] = indep;
  out["repGt10"] = board0.simpleRepetitionBoundGt(lastMove, 10);
  return out;
}

int main(int argc, const char* argv[]) {
  if(argc != 6) {
    std::cerr << "Usage: board_random SEED XSIZE YSIZE NUMMOVES MULTI_STONE_SUICIDE" << std::endl;
    return 2;
  }
  Board::initHash();
  Rand rand(argv[1]);
  int xSize = Global::stringToInt(argv[2]);
  int ySize = Global::stringToInt(argv[3]);
  int numMoves = Global::stringToInt(argv[4]);
  bool suicide = Global::stringToInt(argv[5]) != 0;
  Board board(xSize, ySize);
  Player pla = P_BLACK;
  json first = describe(board, Board::NULL_LOC, suicide);
  first["move"] = nullptr;
  std::cout << first.dump() << std::endl;
  int consecutivePasses = 0;
  for(int i = 0; i < numMoves && consecutivePasses < 2; i++) {
    std::vector<Loc> candidates;
    for(int y = 0; y < ySize; y++)
      for(int x = 0; x < xSize; x++) {
        Loc loc = Location::getLoc(x, y, xSize);
        if(board.isLegal(loc, pla, suicide) && !board.isSimpleEye(loc, pla))
          candidates.push_back(loc);
      }
    Loc loc = candidates.empty() ? Board::PASS_LOC : candidates[rand.nextUInt((uint32_t)candidates.size())];
    consecutivePasses = loc == Board::PASS_LOC ? consecutivePasses + 1 : 0;
    board.playMoveAssumeLegal(loc, pla);
    json out = describe(board, loc, suicide);
    out["move"] = Location::toString(loc, board);
    out["pla"] = PlayerIO::playerToStringShort(pla);
    std::cout << out.dump() << std::endl;
    pla = getOpp(pla);
  }
  return 0;
}
