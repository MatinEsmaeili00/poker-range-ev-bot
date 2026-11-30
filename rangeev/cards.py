"""
Cards as small integers.

A card is an int from 0 to 51:

    rank index = card >> 2      0 = deuce, 1 = three, ..., 12 = ace
    suit index = card & 3       0 = hearts, 1 = diamonds, 2 = clubs, 3 = spades

The server sends cards as {"rank": 2..14, "suit": "hearts", "label": "2H"} and hides
other players' cards as {"rank": "?", "suit": "?", "label": "??"}.

A "combo" is one of the 1326 possible two-card starting hands. COMBOS[i] is the pair
(low card, high card) and COMBO_INDEX[(a, b)] gives i back.
"""

SUITS = ("hearts", "diamonds", "clubs", "spades")
SUIT_INDEX = {name: i for i, name in enumerate(SUITS)}
RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "hdcs"

COMBOS = [(a, b) for a in range(52) for b in range(a + 1, 52)]
COMBO_INDEX = {combo: i for i, combo in enumerate(COMBOS)}
NUM_COMBOS = len(COMBOS)  # 1326

# For each card, the indexes of the 51 combos that contain it (used for card removal).
COMBOS_WITH_CARD = [[] for _ in range(52)]
for _i, (_a, _b) in enumerate(COMBOS):
    COMBOS_WITH_CARD[_a].append(_i)
    COMBOS_WITH_CARD[_b].append(_i)


def from_server(card):
    """Server card dict -> int 0..51, or None if the card is hidden or missing."""
    if not card or card.get("rank") in (None, "?"):
        return None
    return (int(card["rank"]) - 2) * 4 + SUIT_INDEX[card["suit"]]


def to_server(card):
    """int 0..51 -> server card dict (used by tests)."""
    rank = (card >> 2) + 2
    names = {11: "J", 12: "Q", 13: "K", 14: "A"}
    suit = SUITS[card & 3]
    return {"rank": rank, "suit": suit, "label": f"{names.get(rank, str(rank))}{suit[0].upper()}"}


def label(card):
    """int -> short text like 'Ah' or 'Td'."""
    return RANK_CHARS[card >> 2] + SUIT_CHARS[card & 3]


def parse(text):
    """'Ah Kd' -> [int, int]. Handy in tests and the REPL."""
    out = []
    for token in text.split():
        out.append(RANK_CHARS.index(token[0].upper()) * 4 + SUIT_CHARS.index(token[1].lower()))
    return out


def combo_class(a, b):
    """Two cards -> the usual 169-class name: 'AA', 'AKs', 'T9o'."""
    ra, rb = a >> 2, b >> 2
    if ra < rb:
        ra, rb = rb, ra
    if ra == rb:
        return RANK_CHARS[ra] * 2
    return RANK_CHARS[ra] + RANK_CHARS[rb] + ("s" if (a & 3) == (b & 3) else "o")
