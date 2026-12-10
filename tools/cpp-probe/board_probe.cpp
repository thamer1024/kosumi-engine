// Plays moves on an empty board with KataGo 1.18.1 and prints the result as JSON.
//
// Usage: board_probe SIZE [B:LOC|W:LOC ...]   (LOC as in GTP, e.g. D4 or pass)
// Prints {"size":N,"board":["row", ...],"nextPla":"B"|"W","legal":true|false} where each row
// is KataGo's Board::toStringSimple text from the top, and "legal" says every move was legal.
#include "core/global.h"
#include "game/boardhistory.h"
#include "external/nlohmann_json/json.hpp"

#include <iostream>

using json = nlohmann::json;

int main(int argc, const char* argv[]) {
  if(argc < 2) {
    std::cerr << "Usage: board_probe SIZE [B:LOC|W:LOC ...]" << std::endl;
    return 2;
  }
  Board::initHash();
  int size = Global::stringToInt(argv[1]);
  Board board(size, size);
  Rules rules = Rules::getTrompTaylorish();
  Player pla = P_BLACK;
  BoardHistory hist(board, pla, rules, 0, BoardHistoryModes());
  bool legal = true;
  for(int i = 2; i < argc; i++) {
    std::string arg(argv[i]);
    if(arg.size() < 3 || arg[1] != ':') {
      std::cerr << "Bad move: " << arg << std::endl;
      return 2;
    }
    Player movePla = (arg[0] == 'B' || arg[0] == 'b') ? P_BLACK : P_WHITE;
    Loc loc = Location::ofString(arg.substr(2), board);
    if(!hist.isLegal(board, loc, movePla)) {
      legal = false;
      break;
    }
    hist.makeBoardMoveAssumeLegal(board, loc, movePla, NULL);
    pla = getOpp(movePla);
  }
  json out;
  out["size"] = size;
  out["board"] = Global::split(Global::trim(Board::toStringSimple(board, '\n')), '\n');
  out["nextPla"] = pla == P_BLACK ? "B" : "W";
  out["legal"] = legal;
  std::cout << out.dump() << std::endl;
  return 0;
}
