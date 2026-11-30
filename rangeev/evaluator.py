"""
Fast poker hand evaluator (5, 6 or 7 cards) built from lookup tables.

Why not treys (what the old bot uses)? treys scores a 7-card hand by trying all 21
five-card subsets. This bot runs Monte Carlo with weighted opponent ranges and needs
many more evaluations per decision, so it uses two tables built once at import:

  NONFLUSH  key = the multiset of ranks (how many 2s, 3s, ... aces)  -> best non-flush value
  FLUSH     key = 13-bit mask of the ranks in one suit (5+ cards)     -> flush / straight-flush value

A hand's value is max(NONFLUSH[ranks], FLUSH[suited ranks]). That works because the
category is stored in the top bits: a full house or quads (non-flush table) beats any
plain flush, and a straight flush beats everything.

Value layout (higher is better), ranks are 2..14:

    category << 20 | kicker1 << 16 | kicker2 << 12 | kicker3 << 8 | kicker4 << 4 | kicker5

    category: 8 straight flush, 7 quads, 6 full house, 5 flush, 4 straight,
              3 trips, 2 two pair, 1 pair, 0 high card

The tie-breakers are exactly the ones the official engine uses in
PokerEngine._evaluate_five, so two hands compare the same way in both
(tests/test_evaluator.py checks this on many random deals against the real engine).
"""

# Each rank gets 3 bits in the rank-multiset key, enough for a count of 0..4.
RANK_KEY = [1 << (3 * r) for r in range(13)]
CARD_RANK_KEY = [RANK_KEY[c >> 2] for c in range(52)]
CARD_SUIT = [c & 3 for c in range(52)]
CARD_BIT = [1 << (c >> 2) for c in range(52)]

HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = ["high card", "pair", "two pair", "trips", "straight", "flush",
                  "full house", "quads", "straight flush"]


def _pack(category, kickers):
    value = category
    for i in range(5):
        value = (value << 4) | (kickers[i] if i < len(kickers) else 0)
    return value


def category_of(value):
    return value >> 20


# STRAIGHT_HIGH[mask] = the top rank (5..14) of the best straight in a 13-bit rank mask, or 0.
STRAIGHT_HIGH = [0] * 8192
for _mask in range(8192):
    for _high in range(12, 3, -1):            # rank index of the top card: ace .. six
        _window = 0b11111 << (_high - 4)
        if _mask & _window == _window:
            STRAIGHT_HIGH[_mask] = _high + 2
            break
    else:
        if _mask & 0b1000000001111 == 0b1000000001111:   # A-2-3-4-5, the "wheel"
            STRAIGHT_HIGH[_mask] = 5


def _best_nonflush(counts):
    """counts[r] = how many cards of rank index r. Returns the packed value."""
    order = [r for r in range(12, -1, -1) if counts[r]]          # ranks present, high to low
    quads = [r for r in order if counts[r] == 4]
    trips = [r for r in order if counts[r] == 3]
    pairs = [r for r in order if counts[r] == 2]
    mask = 0
    for r in order:
        mask |= 1 << r
    straight = STRAIGHT_HIGH[mask]

    if quads:
        q = quads[0]
        kicker = next(r for r in order if r != q)
        return _pack(QUADS, [q + 2, kicker + 2])
    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = max(([trips[1]] if len(trips) >= 2 else []) + pairs[:1])
        return _pack(FULL_HOUSE, [t + 2, p + 2])
    if straight:
        return _pack(STRAIGHT, [straight])
    if trips:
        t = trips[0]
        kickers = [r for r in order if r != t][:2]
        return _pack(TRIPS, [t + 2] + [k + 2 for k in kickers])
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kicker = next(r for r in order if r != p1 and r != p2)
        return _pack(TWO_PAIR, [p1 + 2, p2 + 2, kicker + 2])
    if pairs:
        p = pairs[0]
        kickers = [r for r in order if r != p][:3]
        return _pack(PAIR, [p + 2] + [k + 2 for k in kickers])
    return _pack(HIGH_CARD, [r + 2 for r in order[:5]])


def _build_nonflush_table():
    """Every multiset of 5, 6 or 7 ranks (at most 4 of each) -> best non-flush value."""
    table = {}
    counts = [0] * 13

    def fill(rank, left, key):
        if rank == 13:
            if left == 0:
                table[key] = _best_nonflush(counts)
            return
        for n in range(min(4, left) + 1):
            counts[rank] = n
            fill(rank + 1, left - n, key + n * RANK_KEY[rank])
        counts[rank] = 0

    for size in (5, 6, 7):
        fill(0, size, 0)
    return table


def _build_flush_table():
    """13-bit rank mask of one suit with 5+ cards -> flush or straight-flush value."""
    table = [0] * 8192
    for mask in range(8192):
        if bin(mask).count("1") < 5:
            continue
        high = STRAIGHT_HIGH[mask]
        if high:
            table[mask] = _pack(STRAIGHT_FLUSH, [high])
        else:
            ranks = [r + 2 for r in range(12, -1, -1) if mask >> r & 1][:5]
            table[mask] = _pack(FLUSH, ranks)
    return table


NONFLUSH = _build_nonflush_table()
FLUSH_TABLE = _build_flush_table()


def evaluate(cards):
    """Value of the best 5-card hand among 5, 6 or 7 cards (ints 0..51). Higher is better."""
    key = 0
    suit_masks = [0, 0, 0, 0]
    suit_counts = [0, 0, 0, 0]
    for c in cards:
        key += CARD_RANK_KEY[c]
        s = c & 3
        suit_masks[s] |= CARD_BIT[c]
        suit_counts[s] += 1
    value = NONFLUSH[key]
    for s in range(4):
        if suit_counts[s] >= 5:
            flush_value = FLUSH_TABLE[suit_masks[s]]
            if flush_value > value:
                value = flush_value
    return value


def prepare_board(board):
    """
    Pre-compute what all players share, so each player costs only a few operations.

    Returns (rank_key, flush_suit, flush_suit_mask). flush_suit is -1 when the board has
    fewer than 3 cards of any suit (then nobody can make a flush with 2 hole cards).
    """
    key = 0
    suit_masks = [0, 0, 0, 0]
    suit_counts = [0, 0, 0, 0]
    for c in board:
        key += CARD_RANK_KEY[c]
        s = c & 3
        suit_masks[s] |= CARD_BIT[c]
        suit_counts[s] += 1
    flush_suit = -1
    for s in range(4):
        if suit_counts[s] >= 3:
            flush_suit = s
    return key, flush_suit, suit_masks[flush_suit] if flush_suit >= 0 else 0


def evaluate_with(prepared, a, b):
    """Value of hole cards a, b on a board prepared by prepare_board (3 to 5 board cards)."""
    key, flush_suit, mask = prepared
    value = NONFLUSH[key + CARD_RANK_KEY[a] + CARD_RANK_KEY[b]]
    if flush_suit >= 0:
        if CARD_SUIT[a] == flush_suit:
            mask |= CARD_BIT[a]
        if CARD_SUIT[b] == flush_suit:
            mask |= CARD_BIT[b]
        flush_value = FLUSH_TABLE[mask]
        if flush_value > value:
            value = flush_value
    return value


def describe(value):
    """Readable name of a hand value, e.g. 'two pair'."""
    return CATEGORY_NAMES[value >> 20]
