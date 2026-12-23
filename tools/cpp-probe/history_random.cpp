// Plays a random game with KataGo 1.19.0's BoardHistory and prints, after every move, the
// history state as one JSON line.
//
// Usage: history_random SEED SIZE RULES NUMMOVES PASS_PERCENT HANDICAP PREVENT_ENCORE MODES RESTART_PERCENT
//   HANDICAP: number of black moves in a row at the start, with
//             setAssumeMultipleStartingBlackMovesAreHandicap(true).
//   MODES: 0..3, bit 0 alwaysComputePassAliveUnderSuicideRules, bit 1 excludeTerritoryAdjacentToAtari.
//   RESTART_PERCENT: how often the player who just moved moves again, after
//                    restartWithPlayerToMove, which is how the analysis engine plays such moves.
// Moves are drawn with Rand(SEED) from hist.isLegal moves that do not fill an own simple eye,
// or a pass with PASS_PERCENT percent. When no such move is left, 70% of the time any legal
// move is drawn instead, otherwise it passes.
#include "core/global.h"
#include "core/rand.h"
#include "game/boardhistory.h"
#include "game/graphhash.h"
#include "external/nlohmann_json/json.hpp"

#include <iostream>

using json = nlohmann::json;

static std::string mapString(const Board& b, const bool* m) {
  std::string s;
  for(int y = 0; y < b.y_size; y++)
    for(int x = 0; x < b.x_size; x++)
      s += m[Location::getLoc(x, y, b.x_size)] ? '1' : '0';
  return s;
}

static std::string areaString(const Board& b, const Color* area) {
  std::string s;
  for(int y = 0; y < b.y_size; y++)
    for(int x = 0; x < b.x_size; x++)
      s += PlayerIO::colorToChar(area[Location::getLoc(x, y, b.x_size)]);
  return s;
}

static json describe(const Board& board, const BoardHistory& hist) {
  json out;
  Player pla = hist.presumedNextMovePla;
  out["board"] = Board::toStringSimple(board, '|');
  out["next"] = PlayerIO::playerToStringShort(pla);
  bool legal[Board::MAX_ARR_SIZE] = {};
  for(int y = 0; y < board.y_size; y++)
    for(int x = 0; x < board.x_size; x++) {
      Loc loc = Location::getLoc(x, y, board.x_size);
      legal[loc] = hist.isLegal(board, loc, pla);
    }
  out["legal"] = mapString(board, legal);
  out["passLegal"] = hist.isLegal(board, Board::PASS_LOC, pla);
  out["superKo"] = mapString(board, hist.superKoBanned);
  out["koRecap"] = mapString(board, hist.koRecapBlocked);
  out["encore"] = hist.encorePhase;
  out["passes"] = hist.consecutiveEndingPasses;
  out["finished"] = hist.isGameFinished;
  out["winner"] = PlayerIO::playerToStringShort(hist.winner);
  out["score"] = hist.finalWhiteMinusBlackScore;
  out["scored"] = hist.isScored;
  out["noResult"] = hist.isNoResult;
  out["pastEnd"] = hist.isPastNormalPhaseEnd;
  out["bonus"] = hist.scoringState.whiteBonusScore;
  out["hcBonus"] = hist.whiteHandicapBonusScore;
  out["button"] = hist.scoringState.hasButton;
  out["selfKomi"] = hist.currentSelfKomi(pla, 0.5);
  out["passEndsPhase"] = hist.passWouldEndPhase(board, pla);
  out["passEndsGame"] = hist.passWouldEndGame(board, pla);
  out["suppress"] = hist.shouldSuppressEndGameFromFriendlyPass(board, pla);
  out["turn"] = hist.getCurrentTurnNumber();
  out["numHandicap"] = hist.computeNumHandicapStones();
  out["blackPassOrWhiteFirst"] = hist.hasBlackPassOrWhiteFirst();
  out["sitHash"] = BoardHistory::getSituationRulesAndKoHash(board, hist, pla, 0.5).toString();
  out["sitHashDraw1"] = BoardHistory::getSituationRulesAndKoHash(board, hist, pla, 1.0, BoardHistoryModes(true, true)).toString();
  out["graphHash"] = GraphHash::getGraphHashFromScratch(hist, pla, 11, 0.5).toString();
  out["graphHash3"] = GraphHash::getGraphHashFromScratch(hist, pla, 3, 1.0).toString();
  out["prevPosHash"] = BoardHistory::getSituationAndSimpleKoAndPrevPosHash(board, hist, pla).toString();
  Color area[Board::MAX_ARR_SIZE];
  hist.getAreaNow(board, area);
  out["areaNow"] = areaString(board, area);
  BoardHistory copy(hist);
  copy.endAndScoreGameNow(board, area);
  out["endScore"] = copy.finalWhiteMinusBlackScore;
  out["endArea"] = areaString(board, area);
  BoardHistory copy2(hist);
  copy2.endGameIfAllPassAlive(board);
  out["allPassAlive"] = copy2.isGameFinished ? copy2.finalWhiteMinusBlackScore : -1000.0f;
  BoardHistory start = hist.copyToInitial();
  out["startBonus"] = start.scoringState.whiteBonusScore;
  out["startHcBonus"] = start.whiteHandicapBonusScore;
  out["startButton"] = start.scoringState.hasButton;
  out["startTurn"] = start.getCurrentTurnNumber();
  return out;
}

int main(int argc, const char* argv[]) {
  if(argc != 10) {
    std::cerr << "Usage: history_random SEED SIZE RULES NUMMOVES PASS_PERCENT HANDICAP PREVENT_ENCORE MODES RESTART_PERCENT" << std::endl;
    return 2;
  }
  Board::initHash();
  Rand rand(argv[1]);
  int size = Global::stringToInt(argv[2]);
  Rules rules = Rules::parseRules(argv[3]);
  int numMoves = Global::stringToInt(argv[4]);
  int passPercent = Global::stringToInt(argv[5]);
  int handicap = Global::stringToInt(argv[6]);
  bool preventEncore = Global::stringToInt(argv[7]) != 0;
  int modesBits = Global::stringToInt(argv[8]);
  int restartPercent = Global::stringToInt(argv[9]);
  BoardHistoryModes modes((modesBits & 1) != 0, (modesBits & 2) != 0);

  Board board(size, size);
  BoardHistory hist(board, P_BLACK, rules, 0, modes);
  if(handicap > 0)
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(true);
  json first = describe(board, hist);
  std::cout << first.dump() << std::endl;
  for(int i = 0; i < numMoves && !hist.isGameFinished; i++) {
    bool restart = i >= handicap && restartPercent > 0 && (int)rand.nextUInt(100) < restartPercent;
    if(restart)
      hist.restartWithPlayerToMove(board, getOpp(hist.presumedNextMovePla));
    Player pla = i < handicap ? P_BLACK : hist.presumedNextMovePla;
    std::vector<Loc> candidates;
    for(int y = 0; y < size; y++)
      for(int x = 0; x < size; x++) {
        Loc loc = Location::getLoc(x, y, size);
        bool ok = i < handicap ? board.isLegal(loc, pla, rules.multiStoneSuicideLegal) : hist.isLegal(board, loc, pla);
        if(ok && !board.isSimpleEye(loc, pla))
          candidates.push_back(loc);
      }
    //When only eye-filling moves are left, sometimes play one anyway, so that groups die and
    //the game goes on long enough for kos, superko and encore ko captures.
    if(candidates.empty() && i >= handicap && (int)rand.nextUInt(100) < 70) {
      for(int y = 0; y < size; y++)
        for(int x = 0; x < size; x++) {
          Loc loc = Location::getLoc(x, y, size);
          if(hist.isLegal(board, loc, pla))
            candidates.push_back(loc);
        }
    }
    Loc loc;
    if(candidates.empty() || (i >= handicap && (int)rand.nextUInt(100) < passPercent))
      loc = Board::PASS_LOC;
    else
      loc = candidates[rand.nextUInt((uint32_t)candidates.size())];
    if(i < handicap)
      hist.makeBoardMoveTolerant(board, loc, pla, preventEncore);
    else
      hist.makeBoardMoveAssumeLegal(board, loc, pla, NULL, preventEncore);
    json out = describe(board, hist);
    out["move"] = Location::toString(loc, board);
    out["pla"] = PlayerIO::playerToStringShort(pla);
    if(restart)
      out["restart"] = true;
    std::cout << out.dump() << std::endl;
  }
  return 0;
}
