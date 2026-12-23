//! The Go board: stones, chains, captures, simple ko, ladders and pass-alive area.
//!
//! KataGo 1.19.0 `cpp/game/board.h` and `board.cpp`. The data layout (a padded array with
//! walls, chains as circular linked lists with a head) is kept the same as KataGo's, because
//! the order of the lists decides the order of moves in the ladder search, whose node budget
//! makes the result depend on that order.

use std::sync::LazyLock;

use crate::core::hash::{Hash128, murmur_mix, split_mix64};
use crate::core::rand::Rand;

/// Largest board edge. KataGo `Board::MAX_LEN` (`COMPILE_MAX_BOARD_LEN` = 19).
pub const MAX_LEN: usize = 19;
/// Largest number of playable points. KataGo `Board::MAX_PLAY_SIZE`.
pub const MAX_PLAY_SIZE: usize = MAX_LEN * MAX_LEN;
/// Size of the padded arrays indexed by [`Loc`]. KataGo `Board::MAX_ARR_SIZE`.
pub const MAX_ARR_SIZE: usize = (MAX_LEN + 1) * (MAX_LEN + 2) + 1;

/// Node budget of the ladder search. KataGo `Board::searchIsLadderCaptured`
/// `MAX_LADDER_SEARCH_NODE_BUDGET`.
const MAX_LADDER_SEARCH_NODE_BUDGET: usize = 25000;

/// A player. KataGo `Player` (`P_BLACK` = 1, `P_WHITE` = 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Player {
    /// Black.
    Black,
    /// White.
    White,
}

impl Player {
    /// The other player. KataGo `getOpp`.
    #[must_use]
    pub const fn opp(self) -> Self {
        match self {
            Self::Black => Self::White,
            Self::White => Self::Black,
        }
    }

    /// The stone color of this player.
    pub const fn color(self) -> Color {
        match self {
            Self::Black => Color::Black,
            Self::White => Color::White,
        }
    }

    /// `"B"` or `"W"`. KataGo `PlayerIO::playerToStringShort`.
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Black => "B",
            Self::White => "W",
        }
    }

    /// Parses `b`, `black`, `w` or `white`, ignoring case. KataGo `PlayerIO::tryParsePlayer`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "b" | "black" => Some(Self::Black),
            "w" | "white" => Some(Self::White),
            _ => None,
        }
    }
}

/// The color of a point. KataGo `Color` (`C_EMPTY`, `C_BLACK`, `C_WHITE`, `C_WALL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Color {
    /// No stone.
    #[default]
    Empty = 0,
    /// A black stone.
    Black = 1,
    /// A white stone.
    White = 2,
    /// Off the board.
    Wall = 3,
}

impl Color {
    /// The player owning stones of this color, if any.
    pub const fn player(self) -> Option<Player> {
        match self {
            Self::Black => Some(Player::Black),
            Self::White => Some(Player::White),
            Self::Empty | Self::Wall => None,
        }
    }

    /// KataGo's numeric value, used to index the Zobrist tables.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// `X`, `O`, `.` or `#`. KataGo `PlayerIO::colorToChar`.
    pub const fn to_char(self) -> char {
        match self {
            Self::Black => 'X',
            Self::White => 'O',
            Self::Empty => '.',
            Self::Wall => '#',
        }
    }
}

impl From<Player> for Color {
    fn from(p: Player) -> Self {
        p.color()
    }
}

impl PartialEq<Player> for Color {
    fn eq(&self, other: &Player) -> bool {
        *self == other.color()
    }
}

/// A point of the padded board array: `(x+1) + (y+1)*(x_size+1)`, or [`Loc::NULL`] or
/// [`Loc::PASS`]. KataGo `Loc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Loc(pub u16);

/// The on-board locations of a board, row by row from the top: [`Board::locs`].
///
/// Steps along a row and over the wall between rows, without a multiplication or a range check
/// for each location: loops over the board run for every position searched.
#[derive(Debug, Clone)]
pub struct Locs {
    /// The next location to give.
    next: u16,
    /// One past the last location of the row `next` is in.
    row_end: u16,
    /// One past the last location of the last row.
    board_end: u16,
    /// From a location to the one below it: the row's length and its wall.
    stride: u16,
}

impl Locs {
    fn new(x_size: usize, y_size: usize) -> Self {
        if x_size == 0 || y_size == 0 {
            return Self {
                next: 0,
                row_end: 0,
                board_end: 0,
                stride: 0,
            };
        }
        let first = Loc::new(0, 0, x_size).0;
        let last = Loc::new(x_size - 1, y_size - 1, x_size).0;
        Self {
            next: first,
            row_end: Loc::new(x_size - 1, 0, x_size).0 + 1,
            board_end: last + 1,
            stride: first - 1,
        }
    }
}

impl Iterator for Locs {
    type Item = Loc;

    #[inline]
    fn next(&mut self) -> Option<Loc> {
        if self.next == self.row_end {
            if self.row_end == self.board_end {
                return None;
            }
            // Over the wall to the start of the next row.
            self.next += 1;
            self.row_end += self.stride;
        }
        let loc = Loc(self.next);
        self.next += 1;
        Some(loc)
    }
}

impl Loc {
    /// No location. KataGo `Board::NULL_LOC`.
    pub const NULL: Self = Self(0);
    /// The pass move. KataGo `Board::PASS_LOC`.
    pub const PASS: Self = Self(1);

    /// The location of `(x, y)`. KataGo `Location::getLoc`.
    pub fn new(x: usize, y: usize, x_size: usize) -> Self {
        Self(u16::try_from((x + 1) + (y + 1) * (x_size + 1)).expect("board is at most 19x19"))
    }

    /// The x coordinate, -1 for points on the left wall. KataGo `Location::getX`.
    pub fn x(self, x_size: usize) -> i32 {
        i32::from(self.0) % (x_size as i32 + 1) - 1
    }

    /// The y coordinate. KataGo `Location::getY`.
    pub fn y(self, x_size: usize) -> i32 {
        i32::from(self.0) / (x_size as i32 + 1) - 1
    }

    /// The index into padded arrays.
    pub const fn i(self) -> usize {
        self.0 as usize
    }

    fn offset(self, delta: i16) -> Self {
        Self(self.0.wrapping_add_signed(delta))
    }

    /// Whether two locations are orthogonally adjacent. KataGo `Location::isAdjacent`.
    pub fn is_adjacent(self, other: Self, x_size: usize) -> bool {
        let w = x_size as i32 + 1;
        let d = i32::from(self.0) - i32::from(other.0);
        d == w || d == -w || d == 1 || d == -1
    }
}

/// The Zobrist hash tables. KataGo `Board::ZOBRIST_*`, filled by `Board::initHash`.
#[derive(Debug)]
pub struct Zobrist {
    /// Per board width. `ZOBRIST_SIZE_X_HASH`.
    pub size_x: [Hash128; MAX_LEN + 1],
    /// Per board height. `ZOBRIST_SIZE_Y_HASH`.
    pub size_y: [Hash128; MAX_LEN + 1],
    /// Per point and color. `ZOBRIST_BOARD_HASH`.
    pub board: Vec<[Hash128; 4]>,
    /// A second, differently mixed set. `ZOBRIST_BOARD_HASH2`.
    pub board2: Vec<[Hash128; 4]>,
    /// Per player to move. `ZOBRIST_PLAYER_HASH`.
    pub player: [Hash128; 4],
    /// Per simple ko point. `ZOBRIST_KO_LOC_HASH`.
    pub ko_loc: Vec<Hash128>,
    /// Per ko-marked point and color. `ZOBRIST_KO_MARK_HASH`.
    pub ko_mark: Vec<[Hash128; 4]>,
    /// Per encore phase. `ZOBRIST_ENCORE_HASH`.
    pub encore: [Hash128; 3],
    /// Per point and color at the start of the second encore. `ZOBRIST_SECOND_ENCORE_START_HASH`.
    pub second_encore_start: Vec<[Hash128; 4]>,
    /// `ZOBRIST_PASS_ENDS_PHASE`.
    pub pass_ends_phase: Hash128,
    /// `ZOBRIST_GAME_IS_OVER`.
    pub game_is_over: Hash128,
}

impl Zobrist {
    /// KataGo 1.19.0 `Board::initHash`.
    fn new() -> Self {
        let mut rand = Rand::from_seed("Board::initHash()");
        let next = |rand: &mut Rand| {
            let h0 = rand.next_u64();
            let h1 = rand.next_u64();
            Hash128::new(h0, h1)
        };
        let player = std::array::from_fn(|_| next(&mut rand));
        let encore = std::array::from_fn(|_| next(&mut rand));
        let stone = |c: usize| c == Color::Black.index() || c == Color::White.index();

        let mut board = vec![[Hash128::ZERO; 4]; MAX_ARR_SIZE];
        let mut ko_mark = vec![[Hash128::ZERO; 4]; MAX_ARR_SIZE];
        let mut ko_loc = vec![Hash128::ZERO; MAX_ARR_SIZE];
        for i in 0..MAX_ARR_SIZE {
            for j in 0..4 {
                if stone(j) {
                    board[i][j] = next(&mut rand);
                    ko_mark[i][j] = next(&mut rand);
                }
            }
            ko_loc[i] = next(&mut rand);
        }

        let mut rand = Rand::from_seed("Board::initHash() for ZOBRIST_SECOND_ENCORE_START hashes");
        let mut second_encore_start = vec![[Hash128::ZERO; 4]; MAX_ARR_SIZE];
        for entry in &mut second_encore_start {
            for (j, h) in entry.iter_mut().enumerate() {
                if stone(j) {
                    *h = next(&mut rand);
                }
            }
        }

        let mut rand = Rand::from_seed("Board::initHash() for ZOBRIST_SIZE hashes");
        let mut size_x = [Hash128::ZERO; MAX_LEN + 1];
        let mut size_y = [Hash128::ZERO; MAX_LEN + 1];
        for i in 0..=MAX_LEN {
            size_x[i] = next(&mut rand);
            size_y[i] = next(&mut rand);
        }

        let mut rand = Rand::from_seed("Board::initHash() for second set of ZOBRIST hashes");
        let mut board2 = vec![[Hash128::ZERO; 4]; MAX_ARR_SIZE];
        for entry in &mut board2 {
            for h in entry.iter_mut() {
                let raw = next(&mut rand);
                *h = Hash128::new(murmur_mix(raw.hash0), split_mix64(raw.hash1));
            }
        }

        Self {
            size_x,
            size_y,
            board,
            board2,
            player,
            ko_loc,
            ko_mark,
            encore,
            second_encore_start,
            // Based on the sha256 of the constant names, as in KataGo.
            pass_ends_phase: Hash128::new(0x853E_097C_279E_BF4E, 0xE315_3DEF_9E14_A62C),
            game_is_over: Hash128::new(0xb6f9_e465_597a_77ee, 0xf1d5_83d9_60a4_ce7f),
        }
    }
}

/// The Zobrist tables, built on first use.
pub fn zobrist() -> &'static Zobrist {
    static ZOBRIST: LazyLock<Zobrist> = LazyLock::new(Zobrist::new);
    &ZOBRIST
}

/// Data of a chain, stored at its head. KataGo `Board::ChainData`.
#[derive(Debug, Clone, Copy, Default)]
struct ChainData {
    owner: Color,
    num_locs: i32,
    num_liberties: i32,
}

/// What [`Board::play_move_recorded`] returns, to undo the move. KataGo `Board::MoveRecord`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoveRecord {
    pla: Option<Player>,
    loc: Loc,
    ko_loc: Loc,
    /// Bits 0-3: captures in each direction. 0x10: suicide.
    cap_dirs: u8,
}

/// A map from every padded location to a color, used for area results.
pub type ColorMap = [Color; MAX_ARR_SIZE];

/// A Go board with simple ko. Does not enforce turn order. KataGo `Board`.
#[derive(Clone)]
pub struct Board {
    x_size: usize,
    y_size: usize,
    colors: ColorMap,
    chain_data: [ChainData; MAX_ARR_SIZE],
    chain_head: [Loc; MAX_ARR_SIZE],
    next_in_chain: [Loc; MAX_ARR_SIZE],
    ko_loc: Loc,
    pos_hash: Hash128,
    num_black_captures: i32,
    num_white_captures: i32,
    adj_offsets: [i16; 8],
}

/// The levels of a ladder search given room at first: most ladders are read out within them, and
/// a longer one takes more room as it goes.
const LADDER_LEVELS_AT_FIRST: usize = 64;

/// One level of [`Board::search_is_ladder_captured`]: its list of moves in the shared buffer, and
/// the move tried. KataGo's `moveListStarts`, `moveListLens`, `moveListCur` and `records`.
#[derive(Debug, Clone, Copy)]
struct LadderLevel {
    start: usize,
    len: usize,
    /// The index of the move tried, -1 when the list has not been generated.
    cur: isize,
    record: MoveRecord,
}

impl LadderLevel {
    /// A level just entered, whose list will start at `start`.
    fn at(start: usize) -> Self {
        Self {
            start,
            len: 0,
            cur: -1,
            record: MoveRecord::default(),
        }
    }
}

impl std::fmt::Debug for Board {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Board {}x{}\n{}",
            self.x_size,
            self.y_size,
            self.to_string_simple('\n')
        )
    }
}

/// An error for a board size out of range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidBoardSize;

impl std::fmt::Display for InvalidBoardSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Board::init - invalid board size")
    }
}

impl std::error::Error for InvalidBoardSize {}

impl Board {
    /// An empty board. KataGo `Board::Board(int x, int y)` and `Board::init`.
    pub fn new(x_size: usize, y_size: usize) -> Result<Self, InvalidBoardSize> {
        if x_size > MAX_LEN || y_size > MAX_LEN {
            return Err(InvalidBoardSize);
        }
        let z = zobrist();
        let mut colors = [Color::Wall; MAX_ARR_SIZE];
        for y in 0..y_size {
            for x in 0..x_size {
                colors[Loc::new(x, y, x_size).i()] = Color::Empty;
            }
        }
        let w = i16::try_from(x_size).expect("checked above") + 1;
        Ok(Self {
            x_size,
            y_size,
            colors,
            chain_data: [ChainData::default(); MAX_ARR_SIZE],
            chain_head: [Loc::NULL; MAX_ARR_SIZE],
            next_in_chain: [Loc::NULL; MAX_ARR_SIZE],
            ko_loc: Loc::NULL,
            pos_hash: z.size_x[x_size] ^ z.size_y[y_size],
            num_black_captures: 0,
            num_white_captures: 0,
            adj_offsets: [-w, -1, 1, w, -w - 1, -w + 1, w - 1, w + 1],
        })
    }

    /// Board width.
    pub const fn x_size(&self) -> usize {
        self.x_size
    }

    /// Board height.
    pub const fn y_size(&self) -> usize {
        self.y_size
    }

    /// The color at a location.
    pub fn color(&self, loc: Loc) -> Color {
        self.colors[loc.i()]
    }

    /// The colors of all padded locations.
    pub const fn colors(&self) -> &ColorMap {
        &self.colors
    }

    /// The simple ko point, or [`Loc::NULL`].
    pub const fn ko_loc(&self) -> Loc {
        self.ko_loc
    }

    /// The Zobrist hash of the stones (not the ko point or the player to move).
    pub const fn pos_hash(&self) -> Hash128 {
        self.pos_hash
    }

    /// Number of black stones captured so far.
    pub const fn num_black_captures(&self) -> i32 {
        self.num_black_captures
    }

    /// Number of white stones captured so far.
    pub const fn num_white_captures(&self) -> i32 {
        self.num_white_captures
    }

    /// Sets the capture counts, as `BoardHistory` does when clearing.
    pub fn set_num_captures(&mut self, black: i32, white: i32) {
        self.num_black_captures = black;
        self.num_white_captures = white;
    }

    /// The four orthogonal neighbors, in KataGo's order (up, left, right, down).
    pub(crate) fn adj4(&self, loc: Loc) -> [Loc; 4] {
        std::array::from_fn(|i| loc.offset(self.adj_offsets[i]))
    }

    /// All on-board locations in KataGo's order (row by row from the top).
    pub fn locs(&self) -> Locs {
        Locs::new(self.x_size, self.y_size)
    }

    fn head(&self, loc: Loc) -> Loc {
        self.chain_head[loc.i()]
    }

    /// The head of the chain at `loc`, which identifies the chain. KataGo `Board::chain_head`.
    pub fn chain_head(&self, loc: Loc) -> Loc {
        self.head(loc)
    }

    /// Number of stones of the chain at `loc`, which must hold a stone. KataGo
    /// `Board::getChainSize`.
    pub fn chain_size(&self, loc: Loc) -> i32 {
        self.chain_data[self.head(loc).i()].num_locs
    }

    /// Number of liberties of the chain at `loc`, which must hold a stone. KataGo
    /// `Board::getNumLiberties`.
    pub fn num_liberties(&self, loc: Loc) -> i32 {
        self.chain_data[self.head(loc).i()].num_liberties
    }

    /// The board's `sqrt(x_size * y_size)`. KataGo `Board::sqrtBoardArea`.
    pub fn sqrt_board_area(&self) -> f64 {
        if self.x_size == self.y_size {
            self.x_size as f64
        } else {
            ((self.x_size * self.y_size) as f64).sqrt()
        }
    }

    /// The hash with the simple ko point and the player to move.
    /// KataGo `Board::getSitHashWithSimpleKo`.
    pub fn sit_hash_with_simple_ko(&self, pla: Player) -> Hash128 {
        let z = zobrist();
        let mut h = self.pos_hash;
        if self.ko_loc != Loc::NULL {
            h ^= z.ko_loc[self.ko_loc.i()];
        }
        h ^ z.player[pla.color().index()]
    }

    /// Lifts the simple ko ban. KataGo `Board::clearSimpleKoLoc`.
    pub fn clear_simple_ko_loc(&mut self) {
        self.ko_loc = Loc::NULL;
    }

    /// Sets a simple ko ban directly. KataGo `Board::setSimpleKoLoc`.
    pub fn set_simple_ko_loc(&mut self, loc: Loc) {
        self.ko_loc = loc;
    }

    /// Whether playing here would capture the player's own stones and nothing else.
    /// KataGo `Board::isSuicide`.
    pub fn is_suicide(&self, loc: Loc, pla: Player) -> bool {
        if loc == Loc::PASS {
            return false;
        }
        let opp = pla.opp();
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == Color::Empty
                || (c == pla && self.num_liberties(adj) > 1)
                || (c == opp && self.num_liberties(adj) == 1)
            {
                return false;
            }
        }
        true
    }

    /// Whether the move is a suicide that the rules forbid. KataGo `Board::isIllegalSuicide`.
    pub fn is_illegal_suicide(
        &self,
        loc: Loc,
        pla: Player,
        multi_stone_suicide_legal: bool,
    ) -> bool {
        let opp = pla.opp();
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == Color::Empty
                || (c == pla && (multi_stone_suicide_legal || self.num_liberties(adj) > 1))
                || (c == opp && self.num_liberties(adj) == 1)
            {
                return false;
            }
        }
        true
    }

    /// Fast bounds on the liberties a stone placed here would have.
    /// KataGo `Board::getBoundNumLibertiesAfterPlay`.
    fn bound_num_liberties_after_play(&self, loc: Loc, pla: Player) -> (i32, i32) {
        let opp = pla.opp();
        let mut num_immediate_libs = 0;
        let mut num_caps = 0;
        let mut potential_libs_from_caps = 0;
        let mut num_connection_libs = 0;
        let mut max_connection_libs = 0;
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == Color::Empty {
                num_immediate_libs += 1;
            } else if c == opp {
                let data = self.chain_data[self.head(adj).i()];
                if data.num_liberties == 1 {
                    num_caps += 1;
                    potential_libs_from_caps += data.num_locs;
                }
            } else if c == pla {
                let conn_libs = self.num_liberties(adj) - 1;
                num_connection_libs += conn_libs;
                max_connection_libs = max_connection_libs.max(conn_libs);
            }
        }
        let lower = num_caps + max_connection_libs.max(num_immediate_libs);
        let upper = num_immediate_libs + potential_libs_from_caps + num_connection_libs;
        (lower, upper)
    }

    /// The liberties a stone placed here would have, capped at `max`.
    /// KataGo `Board::getNumLibertiesAfterPlay`.
    pub fn num_liberties_after_play(&self, loc: Loc, pla: Player, max: usize) -> usize {
        let opp = pla.opp();
        let mut libs: Vec<Loc> = Vec::with_capacity(16);
        let mut captured_heads: Vec<Loc> = Vec::with_capacity(4);
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == Color::Empty {
                libs.push(adj);
                if libs.len() >= max {
                    return max;
                }
            } else if c == opp && self.num_liberties(adj) == 1 {
                libs.push(adj);
                if libs.len() >= max {
                    return max;
                }
                let head = self.head(adj);
                if !captured_heads.contains(&head) {
                    captured_heads.push(head);
                }
            }
        }
        let would_be_empty = |lc: Loc| {
            let c = self.color(lc);
            c == Color::Empty || (c == opp && captured_heads.contains(&self.head(lc)))
        };
        let mut connecting_heads: Vec<Loc> = Vec::with_capacity(4);
        for adj in self.adj4(loc) {
            if self.color(adj) != pla {
                continue;
            }
            let head = self.head(adj);
            if connecting_heads.contains(&head) {
                continue;
            }
            connecting_heads.push(head);
            let mut cur = adj;
            loop {
                for possible_lib in self.adj4(cur) {
                    if possible_lib != loc
                        && would_be_empty(possible_lib)
                        && !libs.contains(&possible_lib)
                    {
                        libs.push(possible_lib);
                        if libs.len() >= max {
                            return max;
                        }
                    }
                }
                cur = self.next_in_chain[cur.i()];
                if cur == adj {
                    break;
                }
            }
        }
        libs.len()
    }

    /// Whether the location is the simple ko point. KataGo `Board::isKoBanned`.
    pub fn is_ko_banned(&self, loc: Loc) -> bool {
        loc == self.ko_loc
    }

    /// Whether the location is a point of the board. KataGo `Board::isOnBoard`.
    pub fn is_on_board(&self, loc: Loc) -> bool {
        loc.i() < MAX_ARR_SIZE && self.color(loc) != Color::Wall
    }

    /// Whether the move is legal under simple ko. KataGo `Board::isLegal`.
    pub fn is_legal(&self, loc: Loc, pla: Player, multi_stone_suicide_legal: bool) -> bool {
        loc == Loc::PASS
            || (loc.i() < MAX_ARR_SIZE
                && self.color(loc) == Color::Empty
                && !self.is_ko_banned(loc)
                && !self.is_illegal_suicide(loc, pla, multi_stone_suicide_legal))
    }

    /// Whether the move is legal ignoring simple ko. KataGo `Board::isLegalIgnoringKo`.
    pub fn is_legal_ignoring_ko(
        &self,
        loc: Loc,
        pla: Player,
        multi_stone_suicide_legal: bool,
    ) -> bool {
        loc == Loc::PASS
            || (loc.i() < MAX_ARR_SIZE
                && self.color(loc) == Color::Empty
                && !self.is_illegal_suicide(loc, pla, multi_stone_suicide_legal))
    }

    /// Whether the point is a simple eye of the player. KataGo `Board::isSimpleEye`.
    pub fn is_simple_eye(&self, loc: Loc, pla: Player) -> bool {
        if self.color(loc) != Color::Empty {
            return false;
        }
        let mut against_wall = false;
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == Color::Wall {
                against_wall = true;
            } else if c != pla {
                return false;
            }
        }
        let opp = pla.opp();
        let num_opp_corners = (4..8)
            .filter(|&i| self.color(loc.offset(self.adj_offsets[i])) == opp)
            .count();
        !(num_opp_corners >= 2 || (against_wall && num_opp_corners >= 1))
    }

    /// Whether playing here would capture. KataGo `Board::wouldBeCapture`.
    pub fn would_be_capture(&self, loc: Loc, pla: Player) -> bool {
        if self.color(loc) != Color::Empty {
            return false;
        }
        let opp = pla.opp();
        self.adj4(loc)
            .into_iter()
            .any(|adj| self.color(adj) == opp && self.num_liberties(adj) == 1)
    }

    /// The single stone a ko capture here would take, or [`Loc::NULL`].
    /// KataGo `Board::getKoCaptureLoc`.
    pub fn ko_capture_loc(&self, loc: Loc, pla: Player) -> Loc {
        if self.color(loc) != Color::Empty {
            return Loc::NULL;
        }
        let opp = pla.opp();
        let mut capturable = Loc::NULL;
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c != Color::Wall && c != opp {
                return Loc::NULL;
            }
            if c == opp && self.num_liberties(adj) == 1 {
                if capturable != Loc::NULL {
                    return Loc::NULL;
                }
                capturable = adj;
            }
        }
        if capturable == Loc::NULL || self.chain_size(capturable) != 1 {
            return Loc::NULL;
        }
        capturable
    }

    /// Whether playing here would be a capture in a simple ko mouth.
    /// KataGo `Board::wouldBeKoCapture`.
    pub fn would_be_ko_capture(&self, loc: Loc, pla: Player) -> bool {
        self.ko_capture_loc(loc, pla) != Loc::NULL
    }

    /// Whether the point touches a stone of the player. KataGo `Board::isAdjacentToPla`.
    pub fn is_adjacent_to_pla(&self, loc: Loc, pla: Player) -> bool {
        self.adj4(loc).into_iter().any(|adj| self.color(adj) == pla)
    }

    /// Whether the point touches or is diagonal to a stone of the player.
    /// KataGo `Board::isAdjacentOrDiagonalToPla`.
    pub fn is_adjacent_or_diagonal_to_pla(&self, loc: Loc, pla: Player) -> bool {
        self.adj_offsets
            .iter()
            .any(|&d| self.color(loc.offset(d)) == pla)
    }

    /// Whether the point touches the chain at `chain`. KataGo `Board::isAdjacentToChain`.
    pub fn is_adjacent_to_chain(&self, loc: Loc, chain: Loc) -> bool {
        let cc = self.color(chain);
        if cc == Color::Empty {
            return false;
        }
        self.adj4(loc)
            .into_iter()
            .any(|adj| self.color(adj) == cc && self.head(adj) == self.head(chain))
    }

    /// Whether the move connects two distinct player chains that are not pass-alive.
    /// KataGo `Board::isNonPassAliveSelfConnection`.
    pub fn is_non_pass_alive_self_connection(
        &self,
        loc: Loc,
        pla: Player,
        pass_alive_area: &ColorMap,
    ) -> bool {
        if self.color(loc) != Color::Empty || pass_alive_area[loc.i()] == pla {
            return false;
        }
        let Some(non_pass_alive_head) = self
            .adj4(loc)
            .into_iter()
            .find(|&adj| self.color(adj) == pla && pass_alive_area[adj.i()] == Color::Empty)
            .map(|adj| self.head(adj))
        else {
            return false;
        };
        self.adj4(loc)
            .into_iter()
            .any(|adj| self.color(adj) == pla && self.head(adj) != non_pass_alive_head)
    }

    /// Whether the board has no stones. KataGo `Board::isEmpty`.
    pub fn is_empty(&self) -> bool {
        self.locs().all(|loc| self.color(loc) == Color::Empty)
    }

    /// Number of stones. KataGo `Board::numStonesOnBoard`.
    pub fn num_stones_on_board(&self) -> usize {
        self.locs()
            .filter(|&loc| self.color(loc).player().is_some())
            .count()
    }

    /// Number of stones of the player. KataGo `Board::numPlaStonesOnBoard`.
    pub fn num_pla_stones_on_board(&self, pla: Player) -> usize {
        self.locs().filter(|&loc| self.color(loc) == pla).count()
    }

    /// Sets a stone or empties a point, resolving captures and suicide. Returns `false` when
    /// the location is not on the board. KataGo `Board::setStone`.
    pub fn set_stone(&mut self, loc: Loc, color: Color) -> bool {
        if loc.i() >= MAX_ARR_SIZE || self.color(loc) == Color::Wall || color == Color::Wall {
            return false;
        }
        let cur = self.color(loc);
        if cur == color {
        } else if cur == Color::Empty {
            let pla = color.player().expect("color is a stone here");
            if !self.is_illegal_suicide(loc, pla, true) {
                self.play_move_assume_legal(loc, pla);
            }
        } else if color == Color::Empty {
            self.remove_single_stone(loc);
        } else {
            let pla = color.player().expect("color is a stone here");
            self.remove_single_stone(loc);
            if !self.is_suicide(loc, pla) {
                self.play_move_assume_legal(loc, pla);
            }
        }
        self.ko_loc = Loc::NULL;
        true
    }

    /// Sets a stone only if no chain is left without liberties and nothing is captured.
    /// KataGo `Board::setStoneFailIfNoLibs`.
    pub fn set_stone_fail_if_no_libs(&mut self, loc: Loc, color: Color) -> bool {
        if loc.i() >= MAX_ARR_SIZE || self.color(loc) == Color::Wall || color == Color::Wall {
            return false;
        }
        let old_ko_loc = self.ko_loc;
        let cur = self.color(loc);
        if cur == color {
        } else if cur == Color::Empty {
            let pla = color.player().expect("color is a stone here");
            if self.is_suicide(loc, pla) || self.would_be_capture(loc, pla) {
                return false;
            }
            self.play_move_assume_legal(loc, pla);
        } else if color == Color::Empty {
            self.remove_single_stone(loc);
        } else {
            let pla = color.player().expect("color is a stone here");
            self.remove_single_stone(loc);
            if self.is_suicide(loc, pla) || self.would_be_capture(loc, pla) {
                self.play_move_assume_legal(loc, pla.opp());
                self.ko_loc = old_ko_loc;
                return false;
            }
            self.play_move_assume_legal(loc, pla);
        }
        self.ko_loc = Loc::NULL;
        true
    }

    /// Sets several stones; fails if a location repeats or a chain would have no liberties.
    /// KataGo `Board::setStonesFailIfNoLibs`.
    pub fn set_stones_fail_if_no_libs(&mut self, placements: &[(Loc, Color)]) -> bool {
        let mut seen = std::collections::BTreeSet::new();
        if !placements.iter().all(|(loc, _)| seen.insert(*loc)) {
            return false;
        }
        placements
            .iter()
            .all(|&(loc, _)| self.set_stone_fail_if_no_libs(loc, Color::Empty))
            && placements
                .iter()
                .all(|&(loc, c)| self.set_stone_fail_if_no_libs(loc, c))
    }

    /// Rebuilds the hash and all chains from the colors. KataGo `Board::regenChainsFromColors`.
    fn regen_chains_from_colors(&mut self) {
        let z = zobrist();
        self.pos_hash = z.size_x[self.x_size] ^ z.size_y[self.y_size];
        for loc in self.locs() {
            let c = self.color(loc);
            if c.player().is_some() {
                self.pos_hash ^= z.board[loc.i()][c.index()];
                self.chain_head[loc.i()] = Loc::NULL;
            }
        }
        for loc in self.locs() {
            if let Some(pla) = self.color(loc).player()
                && self.head(loc) == Loc::NULL
            {
                self.rebuild_chain(loc, pla);
            }
        }
    }

    /// Overlays the placements, then removes every chain without liberties at once.
    /// Returns the number of stones removed. KataGo `Board::setStonesTolerant`.
    pub fn set_stones_tolerant(&mut self, placements: &[(Loc, Color)]) -> usize {
        for &(loc, color) in placements {
            if loc.i() >= MAX_ARR_SIZE || self.color(loc) == Color::Wall || color == Color::Wall {
                continue;
            }
            self.colors[loc.i()] = color;
        }
        self.regen_chains_from_colors();
        let mut num_removed = 0;
        for loc in self.locs() {
            if self.color(loc).player().is_some() && self.num_liberties(loc) == 0 {
                self.colors[loc.i()] = Color::Empty;
                num_removed += 1;
            }
        }
        if num_removed > 0 {
            self.regen_chains_from_colors();
        }
        self.ko_loc = Loc::NULL;
        num_removed
    }

    /// Plays the move if legal. KataGo `Board::playMove`.
    pub fn play_move(&mut self, loc: Loc, pla: Player, multi_stone_suicide_legal: bool) -> bool {
        if self.is_legal(loc, pla, multi_stone_suicide_legal) {
            self.play_move_assume_legal(loc, pla);
            true
        } else {
            false
        }
    }

    /// Plays a legal move and returns a record to undo it. KataGo `Board::playMoveRecorded`.
    pub fn play_move_recorded(&mut self, loc: Loc, pla: Player) -> MoveRecord {
        let mut record = MoveRecord {
            pla: Some(pla),
            loc,
            ko_loc: self.ko_loc,
            cap_dirs: 0,
        };
        if loc != Loc::PASS {
            let opp = pla.opp();
            for (i, adj) in self.adj4(loc).into_iter().enumerate() {
                if self.color(adj) == opp && self.num_liberties(adj) == 1 {
                    record.cap_dirs |= 1 << i;
                }
            }
            if record.cap_dirs == 0 && self.is_suicide(loc, pla) {
                record.cap_dirs = 0x10;
            }
        }
        self.play_move_assume_legal(loc, pla);
        record
    }

    /// Undoes the last recorded move. KataGo `Board::undo`.
    pub fn undo(&mut self, record: MoveRecord) {
        self.ko_loc = record.ko_loc;
        let loc = record.loc;
        if loc == Loc::PASS {
            return;
        }
        let pla = record.pla.expect("records of board moves have a player");
        for (i, adj) in self.adj4(loc).into_iter().enumerate() {
            if record.cap_dirs & (1 << i) != 0 && self.color(adj) == Color::Empty {
                self.add_chain(adj, pla.opp());
                let n = self.chain_size(adj);
                match pla {
                    Player::Black => self.num_white_captures -= n,
                    Player::White => self.num_black_captures -= n,
                }
            }
        }
        if record.cap_dirs == 0x10 {
            self.add_chain(loc, pla);
            let n = self.chain_size(loc);
            match pla {
                Player::Black => self.num_black_captures -= n,
                Player::White => self.num_white_captures -= n,
            }
        }

        self.pos_hash ^= zobrist().board[loc.i()][self.color(loc).index()];
        self.colors[loc.i()] = Color::Empty;
        self.change_surrounding_liberties(loc, pla.opp().color(), 1);

        if self.chain_size(loc) <= 1 {
            return;
        }
        let num_neighbors = self
            .adj4(loc)
            .into_iter()
            .filter(|&a| self.color(a) == pla)
            .count();
        if num_neighbors <= 1 {
            let mut head = self.head(loc);
            if head == loc {
                let new_head = self.next_in_chain[loc.i()];
                let mut cur = loc;
                loop {
                    self.chain_head[cur.i()] = new_head;
                    cur = self.next_in_chain[cur.i()];
                    if cur == loc {
                        break;
                    }
                }
                self.chain_data[new_head.i()] = self.chain_data[head.i()];
                head = new_head;
            }
            let mut cur = head;
            while self.next_in_chain[cur.i()] != loc {
                cur = self.next_in_chain[cur.i()];
            }
            self.next_in_chain[cur.i()] = self.next_in_chain[loc.i()];

            let mut liberty_delta = 1;
            for adj in self.adj4(loc) {
                if self.color(adj) == Color::Empty && !self.is_liberty_of(adj, head) {
                    liberty_delta -= 1;
                }
            }
            self.chain_data[head.i()].num_liberties += liberty_delta;
            self.chain_data[head.i()].num_locs -= 1;
        } else {
            let mut cur = loc;
            loop {
                self.chain_head[cur.i()] = Loc::NULL;
                cur = self.next_in_chain[cur.i()];
                if cur == loc {
                    break;
                }
            }
            for adj in self.adj4(loc) {
                if self.color(adj) == pla && self.head(adj) == Loc::NULL {
                    self.rebuild_chain(adj, pla);
                }
            }
        }
    }

    /// The position hash after a move on an empty point. KataGo `Board::getPosHashAfterMove`.
    pub fn pos_hash_after_move(&self, loc: Loc, pla: Player) -> Hash128 {
        if loc == Loc::PASS {
            return self.pos_hash;
        }
        let zb = &zobrist().board;
        let mut hash = self.pos_hash ^ zb[loc.i()][pla.color().index()];
        let opp = pla.opp();
        let mut would_be_suicide = true;
        let mut captured_heads: Vec<Loc> = Vec::with_capacity(4);
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == Color::Empty || (c == pla && self.num_liberties(adj) > 1) {
                would_be_suicide = false;
            } else if c == opp && self.num_liberties(adj) == 1 {
                let head = self.head(adj);
                if !captured_heads.contains(&head) {
                    captured_heads.push(head);
                    would_be_suicide = false;
                    self.for_each_in_chain(adj, |cur| hash ^= zb[cur.i()][opp.color().index()]);
                }
            }
        }
        if would_be_suicide {
            for adj in self.adj4(loc) {
                if self.color(adj) == pla && self.num_liberties(adj) == 1 {
                    let head = self.head(adj);
                    if !captured_heads.contains(&head) {
                        captured_heads.push(head);
                        self.for_each_in_chain(adj, |cur| {
                            hash ^= zb[cur.i()][pla.color().index()];
                        });
                    }
                }
            }
            hash ^= zb[loc.i()][pla.color().index()];
        }
        hash
    }

    fn for_each_in_chain(&self, loc: Loc, mut f: impl FnMut(Loc)) {
        let mut cur = loc;
        loop {
            f(cur);
            cur = self.next_in_chain[cur.i()];
            if cur == loc {
                break;
            }
        }
    }

    /// Plays a move assumed legal. KataGo `Board::playMoveAssumeLegal`.
    pub fn play_move_assume_legal(&mut self, loc: Loc, pla: Player) {
        if loc == Loc::PASS {
            self.ko_loc = Loc::NULL;
            return;
        }
        let opp = pla.opp();
        let li = loc.i();
        self.colors[li] = pla.color();
        self.pos_hash ^= zobrist().board[li][pla.color().index()];
        self.chain_data[li] = ChainData {
            owner: pla.color(),
            num_locs: 1,
            num_liberties: self.num_immediate_liberties(loc),
        };
        self.chain_head[li] = loc;
        self.next_in_chain[li] = loc;

        let mut num_captured = 0;
        let mut possible_ko_loc = Loc::NULL;
        // Of the four points around, without a list on the heap, as every move played comes here.
        let mut opp_heads_seen = [Loc::NULL; 4];
        let mut num_opp_heads_seen = 0;
        for adj in self.adj4(loc) {
            let c = self.color(adj);
            if c == pla {
                if self.head(adj) == self.head(loc) {
                    continue;
                }
                self.chain_data[self.head(adj).i()].num_liberties -= 1;
                self.merge_chains(adj, loc);
            } else if c == opp {
                let opp_head = self.head(adj);
                if opp_heads_seen[..num_opp_heads_seen].contains(&opp_head) {
                    continue;
                }
                self.chain_data[opp_head.i()].num_liberties -= 1;
                opp_heads_seen[num_opp_heads_seen] = opp_head;
                num_opp_heads_seen += 1;
                if self.num_liberties(adj) == 0 {
                    num_captured += self.remove_chain(adj);
                    possible_ko_loc = adj;
                }
            }
        }

        let own = self.chain_data[self.head(loc).i()];
        self.ko_loc = if num_captured == 1 && own.num_locs == 1 && own.num_liberties == 1 {
            possible_ko_loc
        } else {
            Loc::NULL
        };
        match pla {
            Player::Black => self.num_white_captures += num_captured,
            Player::White => self.num_black_captures += num_captured,
        }

        if self.num_liberties(loc) == 0 {
            let num_suicided = self.chain_size(loc);
            self.remove_chain(loc);
            match pla {
                Player::Black => self.num_black_captures += num_suicided,
                Player::White => self.num_white_captures += num_suicided,
            }
        }
    }

    /// Empty points next to `loc`. KataGo `Board::getNumImmediateLiberties`.
    pub fn num_immediate_liberties(&self, loc: Loc) -> i32 {
        self.adj4(loc)
            .into_iter()
            .filter(|&a| self.color(a) == Color::Empty)
            .count() as i32
    }

    /// KataGo `Board::countHeuristicConnectionLibertiesX2`.
    fn count_heuristic_connection_liberties_x2(&self, loc: Loc, pla: Player) -> i32 {
        self.adj4(loc)
            .into_iter()
            .filter(|&adj| self.color(adj) == pla)
            .map(|adj| self.num_liberties(adj))
            .filter(|&libs| libs > 1)
            .map(|libs| libs * 2 - 3)
            .sum()
    }

    /// Whether the empty point is a liberty of the chain with this head.
    /// KataGo `Board::isLibertyOf`.
    fn is_liberty_of(&self, loc: Loc, head: Loc) -> bool {
        let hc = self.color(head);
        self.adj4(loc)
            .into_iter()
            .any(|adj| self.color(adj) == hc && self.head(adj) == head)
    }

    /// KataGo `Board::mergeChains`.
    fn merge_chains(&mut self, loc1: Loc, loc2: Loc) {
        let mut head1 = self.head(loc1);
        let mut head2 = self.head(loc2);
        if self.chain_data[head1.i()].num_locs < self.chain_data[head2.i()].num_locs {
            std::mem::swap(&mut head1, &mut head2);
        }
        self.chain_data[head1.i()].num_locs += self.chain_data[head2.i()].num_locs;
        let mut num_new_liberties = 0;
        let mut loc = head2;
        loop {
            for adj in self.adj4(loc) {
                if self.color(adj) == Color::Empty && !self.is_liberty_of(adj, head1) {
                    num_new_liberties += 1;
                }
            }
            self.chain_head[loc.i()] = head1;
            if self.next_in_chain[loc.i()] == head2 {
                break;
            }
            loc = self.next_in_chain[loc.i()];
        }
        self.chain_data[head1.i()].num_liberties += num_new_liberties;
        self.next_in_chain[loc.i()] = self.next_in_chain[head1.i()];
        self.next_in_chain[head1.i()] = head2;
    }

    /// Removes a chain and returns the number of stones. KataGo `Board::removeChain`.
    fn remove_chain(&mut self, loc: Loc) -> i32 {
        let opp = self
            .color(loc)
            .player()
            .expect("a chain has an owner")
            .opp();
        let mut num_removed = 0;
        let mut cur = loc;
        loop {
            self.pos_hash ^= zobrist().board[cur.i()][self.color(cur).index()];
            self.colors[cur.i()] = Color::Empty;
            num_removed += 1;
            self.change_surrounding_liberties(cur, opp.color(), 1);
            cur = self.next_in_chain[cur.i()];
            if cur == loc {
                break;
            }
        }
        num_removed
    }

    /// Removes one stone, even from a larger chain. KataGo `Board::removeSingleStone`.
    fn remove_single_stone(&mut self, loc: Loc) {
        let pla = self.color(loc).player().expect("a stone is here");
        let mut locs = Vec::new();
        self.for_each_in_chain(loc, |cur| locs.push(cur));
        self.remove_chain(loc);
        for l in locs {
            if l != loc {
                self.play_move_assume_legal(l, pla);
            }
        }
    }

    /// Flood-fills a chain into an empty region. KataGo `Board::addChain`.
    fn add_chain(&mut self, loc: Loc, pla: Player) {
        self.chain_data[loc.i()] = ChainData {
            owner: pla.color(),
            num_locs: 0,
            num_liberties: 0,
        };
        let front = self.add_chain_helper(loc, loc, loc, pla);
        self.next_in_chain[loc.i()] = front;
    }

    /// KataGo `Board::addChainHelper` (recursive, as in KataGo).
    fn add_chain_helper(&mut self, head: Loc, tail_target: Loc, loc: Loc, pla: Player) -> Loc {
        self.colors[loc.i()] = pla.color();
        self.pos_hash ^= zobrist().board[loc.i()][pla.color().index()];
        self.chain_head[loc.i()] = head;
        self.chain_data[head.i()].num_locs += 1;
        self.next_in_chain[loc.i()] = tail_target;
        self.change_surrounding_liberties(loc, pla.opp().color(), -1);
        let mut next_tail_target = loc;
        for adj in self.adj4(loc) {
            if self.color(adj) == Color::Empty {
                next_tail_target = self.add_chain_helper(head, next_tail_target, adj, pla);
            }
        }
        next_tail_target
    }

    /// Rebuilds the links and liberties of a chain on the board. KataGo `Board::rebuildChain`.
    fn rebuild_chain(&mut self, loc: Loc, pla: Player) {
        self.chain_data[loc.i()] = ChainData {
            owner: pla.color(),
            num_locs: 0,
            num_liberties: 0,
        };
        let front = self.rebuild_chain_helper(loc, loc, loc, pla);
        self.next_in_chain[loc.i()] = front;
    }

    /// KataGo `Board::rebuildChainHelper` (recursive, as in KataGo).
    fn rebuild_chain_helper(&mut self, head: Loc, tail_target: Loc, loc: Loc, pla: Player) -> Loc {
        let adjs = self.adj4(loc);
        let new_libs = adjs
            .iter()
            .filter(|&&a| self.color(a) == Color::Empty && !self.is_liberty_of(a, head))
            .count() as i32;
        self.chain_data[head.i()].num_liberties += new_libs;
        self.chain_head[loc.i()] = head;
        self.chain_data[head.i()].num_locs += 1;
        self.next_in_chain[loc.i()] = tail_target;
        let mut next_tail_target = loc;
        for adj in adjs {
            if self.color(adj) == pla && self.head(adj) != head {
                next_tail_target = self.rebuild_chain_helper(head, next_tail_target, adj, pla);
            }
        }
        next_tail_target
    }

    /// Adds `delta` liberties to each distinct adjacent chain of `color`.
    /// KataGo `Board::changeSurroundingLiberties`.
    fn change_surrounding_liberties(&mut self, loc: Loc, color: Color, delta: i32) {
        let adjs = self.adj4(loc);
        for i in 0..4 {
            let a = adjs[i];
            if self.color(a) != color {
                continue;
            }
            let h = self.head(a);
            let seen = adjs[..i]
                .iter()
                .any(|&b| self.color(b) == color && self.head(b) == h);
            if !seen {
                self.chain_data[h.i()].num_liberties += delta;
            }
        }
    }

    /// Writes the liberties of the chain at `loc` into `buf[buf_idx..]`, skipping those already
    /// in `buf[buf_start..]`. Returns how many were written. KataGo `Board::findLiberties`.
    fn find_liberties(
        &self,
        loc: Loc,
        buf: &mut Vec<Loc>,
        buf_start: usize,
        buf_idx: usize,
    ) -> usize {
        let mut num_found = 0;
        let mut cur = loc;
        loop {
            for lib in self.adj4(cur) {
                if self.color(lib) != Color::Empty {
                    continue;
                }
                let end = buf_idx + num_found;
                if buf[buf_start..end].contains(&lib) {
                    continue;
                }
                if end >= buf.len() {
                    buf.resize(buf.len() * 3 / 2 + 64, Loc::NULL);
                }
                buf[end] = lib;
                num_found += 1;
            }
            cur = self.next_in_chain[cur.i()];
            if cur == loc {
                break;
            }
        }
        num_found
    }

    /// Writes the moves that capture an adjacent opposing chain in atari.
    /// KataGo `Board::findLibertyGainingCaptures`.
    fn find_liberty_gaining_captures(
        &self,
        loc: Loc,
        buf: &mut Vec<Loc>,
        buf_start: usize,
        buf_idx: usize,
    ) -> usize {
        let opp = self
            .color(loc)
            .player()
            .expect("a chain has an owner")
            .opp();
        let mut heads_checked: Vec<Loc> = Vec::new();
        let mut num_found = 0;
        let mut cur = loc;
        loop {
            for adj in self.adj4(cur) {
                if self.color(adj) != opp {
                    continue;
                }
                let head = self.head(adj);
                if self.chain_data[head.i()].num_liberties == 1 && !heads_checked.contains(&head) {
                    num_found += self.find_liberties(adj, buf, buf_start, buf_idx + num_found);
                    heads_checked.push(head);
                }
            }
            cur = self.next_in_chain[cur.i()];
            if cur == loc {
                break;
            }
        }
        num_found
    }

    /// Whether an adjacent opposing chain is in atari. KataGo `Board::hasLibertyGainingCaptures`.
    fn has_liberty_gaining_captures(&self, loc: Loc) -> bool {
        let opp = self
            .color(loc)
            .player()
            .expect("a chain has an owner")
            .opp();
        let mut cur = loc;
        loop {
            if self
                .adj4(cur)
                .into_iter()
                .any(|adj| self.color(adj) == opp && self.num_liberties(adj) == 1)
            {
                return true;
            }
            cur = self.next_in_chain[cur.i()];
            if cur == loc {
                return false;
            }
        }
    }

    /// For a chain with two liberties, whether the attacker can ladder-capture it by playing
    /// first, and on which of the two liberties. KataGo
    /// `Board::searchIsLadderCapturedAttackerFirst2Libs`.
    pub fn search_is_ladder_captured_attacker_first_2_libs(
        &mut self,
        loc: Loc,
        buf: &mut Vec<Loc>,
        working_moves: &mut Vec<Loc>,
    ) -> bool {
        if loc.i() >= MAX_ARR_SIZE {
            return false;
        }
        let Some(pla) = self.color(loc).player() else {
            return false;
        };
        if self.num_liberties(loc) != 2 {
            return false;
        }
        let opp = pla.opp();
        if buf.len() < 2 {
            buf.resize(64, Loc::NULL);
        }
        let num_libs = self.find_liberties(loc, buf, 0, 0);
        debug_assert_eq!(num_libs, 2);
        let (move0, move1) = (buf[0], buf[1]);
        let mut works = [false; 2];
        for (i, mv) in [move0, move1].into_iter().enumerate() {
            if self.is_legal(mv, opp, false) {
                let record = self.play_move_recorded(mv, opp);
                works[i] = self.search_is_ladder_captured(loc, true, buf);
                self.undo(record);
            }
        }
        if works[0] || works[1] {
            working_moves.clear();
            if works[0] {
                working_moves.push(move0);
            }
            if works[1] {
                working_moves.push(move1);
            }
            return true;
        }
        false
    }

    /// Whether the chain at `loc` is in an inescapable atari (`defender_first`) or can be put in
    /// one. The search changes the order of the chain lists. KataGo
    /// `Board::searchIsLadderCaptured`.
    #[expect(
        clippy::too_many_lines,
        reason = "kept as one loop to follow KataGo step by step"
    )]
    pub fn search_is_ladder_captured(
        &mut self,
        loc: Loc,
        defender_first: bool,
        buf: &mut Vec<Loc>,
    ) -> bool {
        if loc.i() >= MAX_ARR_SIZE {
            return false;
        }
        let Some(pla) = self.color(loc).player() else {
            return false;
        };
        let libs = self.num_liberties(loc);
        if libs > 2 || (defender_first && libs > 1) {
            return false;
        }
        let opp = pla.opp();
        let ko_loc_saved = self.ko_loc;
        if defender_first {
            self.ko_loc = Loc::NULL;
        }

        let stack_size = (self.x_size * self.y_size * 3 / 2 + 1) as isize;
        // Only the levels reached are written, as KataGo leaves its arrays of the deepest search
        // on the stack without a value: most searches end after a few moves, and there are many
        // of them for each evaluation.
        let mut levels: Vec<LadderLevel> = Vec::with_capacity(LADDER_LEVELS_AT_FIRST);
        levels.push(LadderLevel::at(0));
        let mut stack_idx: isize = 0;
        let mut search_node_count = 0;
        if buf.is_empty() {
            buf.resize(64, Loc::NULL);
        }

        let mut return_value = false;
        let mut returned_from_deeper = false;

        loop {
            if stack_idx <= -1 {
                self.ko_loc = ko_loc_saved;
                return return_value;
            }
            // Before anything that can return up a level, so that it triggers right after the
            // move that used up the budget, when this level has not moved yet.
            if search_node_count >= MAX_LADDER_SEARCH_NODE_BUDGET {
                stack_idx -= 1;
                while stack_idx >= 0 {
                    self.undo(levels[stack_idx as usize].record);
                    stack_idx -= 1;
                }
                self.ko_loc = ko_loc_saved;
                return false;
            }
            // Too deep to read out: a failed ladder.
            if stack_idx >= stack_size - 1 {
                return_value = false;
                returned_from_deeper = true;
                stack_idx -= 1;
                continue;
            }
            let s = stack_idx as usize;
            let is_defender = defender_first == s.is_multiple_of(2);

            if levels[s].cur == -1 {
                let libs = self.num_liberties(loc);
                let early = if !is_defender && libs <= 1 {
                    Some(true)
                } else if (!is_defender && libs >= 3)
                    || (is_defender && libs >= 2)
                    || (is_defender && self.ko_loc != Loc::NULL)
                {
                    Some(false)
                } else {
                    None
                };
                if let Some(v) = early {
                    return_value = v;
                    returned_from_deeper = true;
                    stack_idx -= 1;
                    continue;
                }

                let start = levels[s].start;
                let mut move_list_len;
                if is_defender {
                    move_list_len = self.find_liberty_gaining_captures(loc, buf, start, start);
                    let num_libs_added =
                        self.find_liberties(loc, buf, start, start + move_list_len);
                    move_list_len += num_libs_added;
                    // The chain has one liberty. `find_liberties` skips points already in the
                    // list, so it is the last element unless it is also a capturing move; then
                    // it is found again in the scratch space past the end of the list.
                    let lone_liberty = if num_libs_added > 0 {
                        buf[start + move_list_len - 1]
                    } else {
                        let end = start + move_list_len;
                        self.find_liberties(loc, buf, end, end);
                        buf[end]
                    };
                    let (lower, upper) = self.bound_num_liberties_after_play(lone_liberty, pla);
                    if lower >= 3 {
                        return_value = false;
                        returned_from_deeper = true;
                        stack_idx -= 1;
                        continue;
                    }
                    if move_list_len == 1 && upper <= 1 {
                        return_value = true;
                        returned_from_deeper = true;
                        stack_idx -= 1;
                        continue;
                    }
                } else {
                    move_list_len = self.find_liberties(loc, buf, start, start);
                    debug_assert_eq!(move_list_len, 2);
                    let mut libs0 = self.num_immediate_liberties(buf[start]);
                    let mut libs1 = self.num_immediate_liberties(buf[start + 1]);

                    if libs0 == 0
                        && libs1 == 0
                        && self.would_be_ko_capture(buf[start], opp)
                        && self.would_be_ko_capture(buf[start + 1], opp)
                        && self.num_liberties_after_play(buf[start], pla, 3) <= 2
                        && self.num_liberties_after_play(buf[start + 1], pla, 3) <= 2
                        && !self.has_liberty_gaining_captures(loc)
                    {
                        return_value = true;
                        returned_from_deeper = true;
                        stack_idx -= 1;
                        continue;
                    }

                    if !buf[start].is_adjacent(buf[start + 1], self.x_size) {
                        if libs0 >= 3 && libs1 >= 3 {
                            return_value = false;
                            returned_from_deeper = true;
                            stack_idx -= 1;
                            continue;
                        } else if libs0 >= 3 {
                            move_list_len = 1;
                        } else if libs1 >= 3 {
                            buf[start] = buf[start + 1];
                            move_list_len = 1;
                        }
                    }
                    if move_list_len > 1 {
                        libs0 = libs0 * 2
                            + self.count_heuristic_connection_liberties_x2(buf[start], pla);
                        libs1 = libs1 * 2
                            + self.count_heuristic_connection_liberties_x2(buf[start + 1], pla);
                        if libs1 > libs0 {
                            buf.swap(start, start + 1);
                        }
                    }
                }
                levels[s].len = move_list_len;
                levels[s].cur = 0;
            } else {
                if returned_from_deeper {
                    self.undo(levels[s].record);
                }
                if (is_defender && !return_value) || (!is_defender && return_value) {
                    returned_from_deeper = true;
                    stack_idx -= 1;
                    continue;
                }
                levels[s].cur += 1;
            }

            if levels[s].cur as usize >= levels[s].len {
                return_value = is_defender;
                returned_from_deeper = true;
                stack_idx -= 1;
                continue;
            }

            let mv = buf[levels[s].start + levels[s].cur as usize];
            let p = if is_defender { pla } else { opp };
            if !self.is_legal(mv, p, false) {
                return_value = is_defender;
                returned_from_deeper = false;
                continue;
            }
            levels[s].record = self.play_move_recorded(mv, p);
            search_node_count += 1;
            stack_idx += 1;
            levels.truncate(s + 1);
            levels.push(LadderLevel::at(levels[s].start + levels[s].len));
        }
    }

    /// The pass-alive stones and territory of both players, and optionally other stones and
    /// big territories. KataGo `Board::calculateArea`.
    pub fn calculate_area(
        &self,
        non_pass_alive_stones: bool,
        safe_big_territories: bool,
        unsafe_big_territories: bool,
        multi_stone_suicide_legal: bool,
    ) -> ColorMap {
        let mut result = [Color::Empty; MAX_ARR_SIZE];
        for pla in [Player::Black, Player::White] {
            self.calculate_area_for_pla(
                pla,
                safe_big_territories,
                unsafe_big_territories,
                multi_stone_suicide_legal,
                &mut result,
            );
        }
        if non_pass_alive_stones {
            for loc in self.locs() {
                if result[loc.i()] == Color::Empty {
                    result[loc.i()] = self.color(loc);
                }
            }
        }
        result
    }

    /// The area without seki regions, and white's minus black's count of independently alive
    /// regions. KataGo `Board::calculateIndependentLifeArea`.
    pub fn calculate_independent_life_area(
        &self,
        keep_territories: bool,
        keep_stones: bool,
        exclude_territory_adjacent_to_atari: bool,
        multi_stone_suicide_legal: bool,
    ) -> (ColorMap, i32) {
        let mut result = [Color::Empty; MAX_ARR_SIZE];
        let mut basic_area = [Color::Empty; MAX_ARR_SIZE];
        for pla in [Player::Black, Player::White] {
            self.calculate_area_for_pla(
                pla,
                true,
                true,
                multi_stone_suicide_legal,
                &mut basic_area,
            );
        }
        for loc in self.locs() {
            if basic_area[loc.i()] == Color::Empty {
                basic_area[loc.i()] = self.color(loc);
            }
        }
        let count = self.calculate_independent_life_area_helper(&basic_area, &mut result);

        if keep_territories {
            for loc in self.locs() {
                let owner = basic_area[loc.i()];
                if owner != Color::Empty && owner != self.color(loc) {
                    let adj_chain_in_atari = exclude_territory_adjacent_to_atari
                        && self.color(loc) == Color::Empty
                        && self
                            .adj4(loc)
                            .into_iter()
                            .any(|adj| self.color(adj) == owner && self.num_liberties(adj) == 1);
                    if !adj_chain_in_atari {
                        result[loc.i()] = owner;
                    }
                }
            }
        }
        if keep_stones {
            for loc in self.locs() {
                let owner = basic_area[loc.i()];
                if owner != Color::Empty && owner == self.color(loc) {
                    result[loc.i()] = owner;
                }
            }
        }
        (result, count)
    }

    /// Benson's algorithm for one player. KataGo `Board::calculateAreaForPla`.
    #[expect(
        clippy::too_many_lines,
        reason = "kept as one function to follow KataGo"
    )]
    fn calculate_area_for_pla(
        &self,
        pla: Player,
        safe_big_territories: bool,
        unsafe_big_territories: bool,
        multi_stone_suicide_legal: bool,
        result: &mut ColorMap,
    ) {
        let opp = pla.opp();
        let mut region_idx_by_loc = [-1i32; MAX_ARR_SIZE];
        let mut next_empty_or_opp = [Loc::NULL; MAX_ARR_SIZE];
        let mut borders_non_pass_alive_pla_by_head = [false; MAX_ARR_SIZE];

        let mut vital_for_pla_heads: Vec<Loc> = Vec::new();
        let mut region_heads: Vec<Loc> = Vec::new();
        let mut vital_start: Vec<usize> = Vec::new();
        let mut vital_len: Vec<usize> = Vec::new();
        let mut num_internal_spaces_max2: Vec<u8> = Vec::new();
        let mut contains_opp: Vec<bool> = Vec::new();
        let mut queue: Vec<Loc> = Vec::with_capacity(MAX_ARR_SIZE);

        let mut at_least_one_pla = false;
        for loc in self.locs() {
            if region_idx_by_loc[loc.i()] != -1 {
                continue;
            }
            let c = self.color(loc);
            if c != Color::Empty {
                at_least_one_pla |= c == pla;
                continue;
            }
            let region_idx = region_heads.len();
            region_heads.push(loc);
            let v_start = vital_for_pla_heads.len();
            vital_start.push(v_start);
            num_internal_spaces_max2.push(0);
            contains_opp.push(false);

            // All adjacent pla heads are candidates, filtered while building the region.
            for adj in self.adj4(loc) {
                if self.color(adj) == pla {
                    let pla_head = self.head(adj);
                    if !vital_for_pla_heads[v_start..].contains(&pla_head) {
                        vital_for_pla_heads.push(pla_head);
                    }
                }
            }
            let mut v_len = vital_for_pla_heads.len() - v_start;

            // Breadth-first region build, as KataGo's `buildRegion` lambda.
            let mut tail_target = loc;
            queue.clear();
            queue.push(loc);
            region_idx_by_loc[loc.i()] = region_idx as i32;
            let mut q_head = 0;
            while q_head < queue.len() {
                let cur = queue[q_head];
                q_head += 1;
                if v_len > 0 && (multi_stone_suicide_legal || self.color(cur) == Color::Empty) {
                    let mut new_len = 0;
                    for i in 0..v_len {
                        let h = vital_for_pla_heads[v_start + i];
                        if self.is_adjacent_to_pla_head(pla, cur, h) {
                            vital_for_pla_heads[v_start + new_len] = h;
                            new_len += 1;
                        }
                    }
                    v_len = new_len;
                }
                if num_internal_spaces_max2[region_idx] < 2 && !self.is_adjacent_to_pla(cur, pla) {
                    num_internal_spaces_max2[region_idx] += 1;
                }
                if self.color(cur) == opp {
                    contains_opp[region_idx] = true;
                }
                next_empty_or_opp[cur.i()] = tail_target;
                tail_target = cur;
                for adj in self.adj4(cur) {
                    let ac = self.color(adj);
                    if (ac == Color::Empty || ac == opp) && region_idx_by_loc[adj.i()] == -1 {
                        queue.push(adj);
                        region_idx_by_loc[adj.i()] = region_idx as i32;
                    }
                }
            }
            next_empty_or_opp[loc.i()] = tail_target;
            vital_for_pla_heads.truncate(v_start + v_len);
            vital_len.push(v_len);
        }

        let all_pla_heads: Vec<Loc> = (0..MAX_ARR_SIZE)
            .map(|i| Loc(i as u16))
            .filter(|&l| self.color(l) == pla && self.head(l) == l)
            .collect();
        let mut pla_has_been_killed = vec![false; all_pla_heads.len()];
        let mut vital_count_by_pla_head = [0i32; MAX_ARR_SIZE];
        for r in 0..region_heads.len() {
            for &h in &vital_for_pla_heads[vital_start[r]..vital_start[r] + vital_len[r]] {
                vital_count_by_pla_head[h.i()] += 1;
            }
        }

        loop {
            let mut killed_anything = false;
            for (i, &pla_head) in all_pla_heads.iter().enumerate() {
                if pla_has_been_killed[i] || vital_count_by_pla_head[pla_head.i()] >= 2 {
                    continue;
                }
                pla_has_been_killed[i] = true;
                killed_anything = true;
                let mut cur = pla_head;
                loop {
                    for adj in self.adj4(cur) {
                        let region_idx = region_idx_by_loc[adj.i()];
                        let ac = self.color(adj);
                        if region_idx >= 0 {
                            let r = region_idx as usize;
                            let rh = region_heads[r].i();
                            if !borders_non_pass_alive_pla_by_head[rh]
                                && (ac == Color::Empty || ac == opp)
                            {
                                borders_non_pass_alive_pla_by_head[rh] = true;
                                for &h in &vital_for_pla_heads
                                    [vital_start[r]..vital_start[r] + vital_len[r]]
                                {
                                    vital_count_by_pla_head[h.i()] -= 1;
                                }
                            }
                        }
                    }
                    cur = self.next_in_chain[cur.i()];
                    if cur == pla_head {
                        break;
                    }
                }
            }
            if !killed_anything {
                break;
            }
        }

        for (i, &pla_head) in all_pla_heads.iter().enumerate() {
            if !pla_has_been_killed[i] {
                self.for_each_in_chain(pla_head, |cur| result[cur.i()] = pla.color());
            }
        }

        for (r, &head) in region_heads.iter().enumerate() {
            let borders = borders_non_pass_alive_pla_by_head[head.i()];
            let should_mark = (num_internal_spaces_max2[r] <= 1 && !borders && at_least_one_pla)
                || (safe_big_territories && !contains_opp[r] && !borders && at_least_one_pla);
            let mark_if_empty = unsafe_big_territories && !contains_opp[r] && at_least_one_pla;
            if !should_mark && !mark_if_empty {
                continue;
            }
            let mut cur = head;
            loop {
                if should_mark || result[cur.i()] == Color::Empty {
                    result[cur.i()] = pla.color();
                }
                cur = next_empty_or_opp[cur.i()];
                if cur == head {
                    break;
                }
            }
        }
    }

    /// KataGo `Board::calculateIndependentLifeAreaHelper`. Returns
    /// `whiteMinusBlackIndependentLifeRegionCount`.
    fn calculate_independent_life_area_helper(
        &self,
        basic_area: &ColorMap,
        result: &mut ColorMap,
    ) -> i32 {
        let mut count = 0;
        let mut is_seki = [false; MAX_ARR_SIZE];
        let mut queue: Vec<Loc> = Vec::with_capacity(MAX_ARR_SIZE);
        for loc in self.locs() {
            let owner = basic_area[loc.i()];
            if owner == Color::Empty || is_seki[loc.i()] {
                continue;
            }
            let atari = self.color(loc) == owner && self.num_liberties(loc) == 1;
            let touches_dame = self
                .adj4(loc)
                .into_iter()
                .any(|a| self.color(a) == Color::Empty && basic_area[a.i()] == Color::Empty);
            if atari || touches_dame {
                is_seki[loc.i()] = true;
                queue.clear();
                queue.push(loc);
                let mut q = 0;
                while q < queue.len() {
                    let next = queue[q];
                    q += 1;
                    for adj in self.adj4(next) {
                        if basic_area[adj.i()] == owner && !is_seki[adj.i()] {
                            is_seki[adj.i()] = true;
                            queue.push(adj);
                        }
                    }
                }
            }
        }
        for loc in self.locs() {
            let owner = basic_area[loc.i()];
            if owner == Color::Empty || is_seki[loc.i()] || result[loc.i()] == owner {
                continue;
            }
            count += if owner == Color::White { 1 } else { -1 };
            result[loc.i()] = owner;
            queue.clear();
            queue.push(loc);
            let mut q = 0;
            while q < queue.len() {
                let next = queue[q];
                q += 1;
                for adj in self.adj4(next) {
                    if basic_area[adj.i()] == owner && result[adj.i()] != owner {
                        result[adj.i()] = owner;
                        queue.push(adj);
                    }
                }
            }
        }
        count
    }

    /// KataGo `Board::isAdjacentToPlaHead`.
    fn is_adjacent_to_pla_head(&self, pla: Player, loc: Loc, pla_head: Loc) -> bool {
        self.adj4(loc)
            .into_iter()
            .any(|adj| self.color(adj) == pla && self.head(adj) == pla_head)
    }

    /// KataGo `Board::countEmptyHelper`.
    fn count_empty_helper(
        &self,
        counted: &mut [bool; MAX_ARR_SIZE],
        initial: Loc,
        count: &mut usize,
        bound: usize,
    ) -> bool {
        if counted[initial.i()] {
            return false;
        }
        *count += 1;
        counted[initial.i()] = true;
        if *count > bound {
            return true;
        }
        let mut to_expand = vec![initial];
        let mut n = 0;
        while n < to_expand.len() {
            let loc = to_expand[n];
            n += 1;
            for adj in self.adj4(loc) {
                if self.color(adj) == Color::Empty && !counted[adj.i()] {
                    *count += 1;
                    counted[adj.i()] = true;
                    if *count > bound {
                        return true;
                    }
                    to_expand.push(adj);
                }
            }
        }
        false
    }

    /// Whether the chain at a just-played move plus the empty regions it touches exceed
    /// `bound` points. KataGo `Board::simpleRepetitionBoundGt`.
    pub fn simple_repetition_bound_gt(&self, loc: Loc, bound: usize) -> bool {
        if loc == Loc::NULL || loc == Loc::PASS {
            return false;
        }
        let mut count = 0usize;
        let mut counted = [false; MAX_ARR_SIZE];
        if self.color(loc) == Color::Empty {
            return self.count_empty_helper(&mut counted, loc, &mut count, bound);
        }
        count += self.chain_size(loc) as usize;
        if count + self.num_liberties(loc) as usize > bound {
            return true;
        }
        let mut cur = loc;
        loop {
            for lib in self.adj4(cur) {
                if self.color(lib) == Color::Empty
                    && self.count_empty_helper(&mut counted, lib, &mut count, bound)
                {
                    return true;
                }
            }
            cur = self.next_in_chain[cur.i()];
            if cur == loc {
                return false;
            }
        }
    }

    /// One character per point, rows from the top, each row followed by `delimiter`.
    /// KataGo `Board::toStringSimple`.
    pub fn to_string_simple(&self, delimiter: char) -> String {
        let mut s = String::with_capacity((self.x_size + 1) * self.y_size);
        for y in 0..self.y_size {
            for x in 0..self.x_size {
                s.push(self.color(Loc::new(x, y, self.x_size)).to_char());
            }
            s.push(delimiter);
        }
        s
    }

    /// Checks the chain lists, liberty counts and hash. KataGo `Board::checkConsistency`.
    pub fn check_consistency(&self) -> Result<(), String> {
        let z = zobrist();
        let mut checked = [false; MAX_ARR_SIZE];
        let mut hash = z.size_x[self.x_size] ^ z.size_y[self.y_size];
        let mut buf = vec![Loc::NULL; 64];
        for i in 0..MAX_ARR_SIZE {
            let loc = Loc(i as u16);
            let (x, y) = (loc.x(self.x_size), loc.y(self.x_size));
            let on_board =
                x >= 0 && y >= 0 && (x as usize) < self.x_size && (y as usize) < self.y_size;
            let c = self.color(loc);
            if !on_board {
                if c != Color::Wall {
                    return Err("Non-WALL value outside of board legal area".into());
                }
                continue;
            }
            match c {
                Color::Black | Color::White => {
                    hash ^= z.board[i][c.index()];
                    if self
                        .adj4(loc)
                        .into_iter()
                        .any(|a| self.color(a) == c && self.head(a) != self.head(loc))
                    {
                        return Err(
                            "Adjacent stones of the same color are in different chains".into()
                        );
                    }
                    if checked[i] {
                        continue;
                    }
                    let head = self.head(loc);
                    let mut stones = 0;
                    let mut pseudo_libs = 0;
                    let mut found_head = false;
                    let mut cur = loc;
                    loop {
                        checked[cur.i()] = true;
                        if self.color(cur) != c || self.head(cur) != head {
                            return Err("Chain is inconsistent".into());
                        }
                        stones += 1;
                        pseudo_libs += self.num_immediate_liberties(cur);
                        found_head |= cur == head;
                        if stones > MAX_PLAY_SIZE as i32 {
                            return Err("Chain exceeds size of board".into());
                        }
                        cur = self.next_in_chain[cur.i()];
                        if cur == loc {
                            break;
                        }
                    }
                    let data = self.chain_data[head.i()];
                    if !found_head
                        || data.owner != c
                        || data.num_locs != stones
                        || data.num_liberties > pseudo_libs
                        || data.num_liberties <= 0
                        || self.find_liberties(loc, &mut buf, 0, 0) as i32 != data.num_liberties
                    {
                        return Err(format!("Chain data is wrong at {i}"));
                    }
                }
                Color::Empty => {}
                Color::Wall => return Err("Wall within board legal area".into()),
            }
        }
        if hash != self.pos_hash {
            return Err("Pos hash does not match expected".into());
        }
        if self.ko_loc != Loc::NULL && self.color(self.ko_loc) != Color::Empty {
            return Err("Simple ko loc is not empty".into());
        }
        if self.ko_loc != Loc::NULL && self.num_immediate_liberties(self.ko_loc) != 0 {
            return Err("Simple ko loc has immediate liberties".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every on-board location once, row by row, on square and oblong boards.
    #[test]
    fn locs_are_the_board_row_by_row() {
        for (xs, ys) in [(19, 19), (9, 9), (2, 2), (13, 7), (7, 13), (19, 2), (2, 19)] {
            let board = Board::new(xs, ys).unwrap();
            let expected: Vec<Loc> = (0..ys)
                .flat_map(|y| (0..xs).map(move |x| Loc::new(x, y, xs)))
                .collect();
            assert_eq!(board.locs().collect::<Vec<_>>(), expected, "{xs}x{ys}");
        }
    }

    fn loc(x: usize, y: usize) -> Loc {
        Loc::new(x, y, 9)
    }

    #[test]
    fn captures_and_simple_ko() {
        let mut b = Board::new(9, 9).unwrap();
        // A ko shape around (1,1) and (2,1).
        for (x, y, p) in [
            (1, 0, Player::Black),
            (0, 1, Player::Black),
            (1, 2, Player::Black),
            (2, 0, Player::White),
            (3, 1, Player::White),
            (2, 2, Player::White),
            (2, 1, Player::Black),
        ] {
            assert!(b.play_move(loc(x, y), p, false));
        }
        assert!(b.play_move(loc(1, 1), Player::White, false));
        assert_eq!(b.color(loc(2, 1)), Color::Empty);
        assert_eq!(b.num_black_captures(), 1);
        assert_eq!(b.ko_loc(), loc(2, 1));
        assert!(!b.is_legal(loc(2, 1), Player::Black, false));
        b.check_consistency().unwrap();
    }

    #[test]
    fn undo_restores_the_position() {
        let mut b = Board::new(9, 9).unwrap();
        let moves = [(4, 4), (4, 3), (3, 3), (5, 3), (3, 4), (4, 2), (5, 4)];
        let mut p = Player::Black;
        for (x, y) in moves {
            b.play_move_assume_legal(loc(x, y), p);
            p = p.opp();
        }
        let before = b.clone();
        let record = b.play_move_recorded(loc(4, 5), p);
        b.undo(record);
        b.check_consistency().unwrap();
        assert_eq!(b.pos_hash(), before.pos_hash());
        assert_eq!(b.colors(), before.colors());
    }

    /// Rows of `x`, `o` and `.`, as KataGo's `Board::parseBoard` reads them.
    fn parse_rows(rows: &[&str]) -> Board {
        let mut b = Board::new(rows[0].len(), rows.len()).unwrap();
        for (y, row) in rows.iter().enumerate() {
            for (x, c) in row.chars().enumerate() {
                let color = match c {
                    'x' => Color::Black,
                    'o' => Color::White,
                    _ => continue,
                };
                assert!(b.set_stone(Loc::new(x, y, rows[0].len()), color));
            }
        }
        b
    }

    /// `1` for stones whose chain `captured` says is caught, `0` for the others.
    fn ladder_map(board: &Board, mut captured: impl FnMut(&mut Board, Loc) -> bool) -> Vec<String> {
        let mut searched = board.clone();
        let rows = (0..board.y_size())
            .map(|y| {
                (0..board.x_size())
                    .map(|x| {
                        let l = Loc::new(x, y, board.x_size());
                        match board.color(l) {
                            Color::Empty | Color::Wall => '.',
                            Color::Black | Color::White if captured(&mut searched, l) => '1',
                            Color::Black | Color::White => '0',
                        }
                    })
                    .collect()
            })
            .collect();
        searched.check_consistency().unwrap();
        assert_eq!(searched.pos_hash(), board.pos_hash());
        rows
    }

    /// KataGo 1.19.0 `cpp/tests/testboardbasic.cpp`
    /// "Ladders 1 Lib, lone liberty is also a capture".
    #[test]
    fn ladder_defender_whose_lone_liberty_captures() {
        let board = parse_rows(&[
            "oxooxx...",
            "...xo....",
            "..xo.....",
            "...x.....",
            ".........",
            ".........",
            ".........",
            ".........",
            ".........",
        ]);
        let mut buf = Vec::new();
        assert_eq!(
            ladder_map(&board, |b, l| b
                .search_is_ladder_captured(l, true, &mut buf)),
            [
                "001100...",
                "...00....",
                "..00.....",
                "...0.....",
                ".........",
                ".........",
                ".........",
                ".........",
                ".........",
            ]
        );
    }

    /// KataGo 1.19.0 `cpp/tests/testboardbasic.cpp`
    /// "Ladders 2 Libs, lone liberty is also a capture deeper in the search".
    #[test]
    fn ladder_defender_whose_lone_liberty_captures_deeper() {
        let board = parse_rows(&[
            "xo..x.o..",
            "......x.x",
            ".....x...",
            "..xx.x.oo",
            ".xoxxoo..",
            "o.o....o.",
            "..x......",
            "o.x...o..",
            "oxo......",
        ]);
        let (mut buf, mut working) = (Vec::new(), Vec::new());
        assert_eq!(
            ladder_map(&board, |b, l| b
                .search_is_ladder_captured_attacker_first_2_libs(
                    l,
                    &mut buf,
                    &mut working
                )),
            [
                "01..0.1..",
                "......0.0",
                ".....0...",
                "..00.0.00",
                ".010000..",
                "0.1....0.",
                "..0......",
                "1.0...0..",
                "100......",
            ]
        );
    }

    #[test]
    fn a_simple_ko_point_must_be_empty() {
        let mut b = parse_rows(&["xx...", "x....", ".....", ".....", "....."]);
        b.check_consistency().unwrap();
        b.ko_loc = Loc::new(0, 0, 5);
        assert!(b.check_consistency().is_err());
    }
}
