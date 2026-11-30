"""
Read the server's state message into plain Python objects.

The message is exactly what the official server sends each bot
(PokerEngine.snapshot(player_id) plus a few table-control fields). Other players'
hole cards are hidden as "??" until a contested showdown.
"""

from dataclasses import dataclass, field

from .cards import from_server

STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")
BOARD_SIZE = {"PREFLOP": 0, "FLOP": 3, "TURN": 4, "RIVER": 5}


@dataclass
class Seat:
    pid: str
    stack: int
    bet: int                  # chips put in on this street
    folded: bool
    all_in: bool
    connected: bool
    dealt: bool               # was dealt into this hand
    profit_loss: int          # settled result of this match so far (changes only at payouts)
    contribution: int         # chips put in during this hand (all streets)
    hole: list | None         # visible hole cards (our own, or anyone's at showdown)

    @property
    def can_act(self):
        return self.dealt and not self.folded and not self.all_in and self.connected


@dataclass
class Table:
    phase: str
    hand_number: int
    hands_completed: int
    current_turn: str | None
    dealer: str | None
    small_blind_player: str | None
    big_blind_player: str | None
    pot: int
    current_bet: int
    minimum_raise: int
    small_blind: int
    big_blind: int
    starting_stack: int
    board: list
    order: list                                   # player ids in seat order
    seats: dict = field(default_factory=dict)     # player id -> Seat

    def next_in_order(self, pid, predicate):
        """First player after pid (going around the table) for whom predicate(seat) is true."""
        if pid not in self.order:
            return None
        n = len(self.order)
        start = self.order.index(pid)
        for offset in range(1, n + 1):
            candidate = self.order[(start + offset) % n]
            if predicate(self.seats[candidate]):
                return candidate
        return None


def read_table(payload):
    """Server state dict -> Table."""
    starting_stack = payload.get("starting_stack", 1000)
    seats = {}
    order = []
    for p in payload["players"]:
        cards = p.get("hole_cards") or []
        visible = [from_server(c) for c in cards]
        hole = visible if len(visible) == 2 and None not in visible else None
        stack = p["stack"]
        profit_loss = p.get("profit_loss", 0)
        seats[p["id"]] = Seat(
            pid=p["id"],
            stack=stack,
            bet=p["bet"],
            folded=p["folded"],
            all_in=p["all_in"],
            connected=p.get("connected", True),
            dealt=len(cards) == 2,
            profit_loss=profit_loss,
            contribution=max(0, starting_stack + profit_loss - stack),
            hole=hole,
        )
        order.append(p["id"])
    board = [from_server(c) for c in payload.get("community_cards") or []]
    return Table(
        phase=payload["phase"],
        hand_number=payload.get("hand_number", 0),
        hands_completed=payload.get("hands_completed", 0),
        current_turn=payload.get("current_turn"),
        dealer=payload.get("dealer"),
        small_blind_player=payload.get("small_blind_player"),
        big_blind_player=payload.get("big_blind_player"),
        pot=payload["pot"],
        current_bet=payload["current_bet"],
        minimum_raise=payload["minimum_raise"],
        small_blind=payload.get("small_blind", 10),
        big_blind=payload.get("big_blind", 20),
        starting_stack=starting_stack,
        board=[c for c in board if c is not None],
        order=order,
        seats=seats,
    )
