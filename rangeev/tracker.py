"""
Work out what every opponent did, from the state messages alone.

The server does not send a list of actions. In the simulator a bot only sees the
table when it is its own turn; on the live server it also gets a message after every
action. Either way, the tracker compares the new table with the last one it saw and
"replays" the betting in seat order:

    * bet went up past the current level  -> raise (or bet)
    * bet went up to the current level    -> call
    * player is now folded                -> fold
    * nothing changed, nothing to call    -> check

Each action found this way:
    1. updates that opponent's long-term model (opponents.py), and
    2. narrows that opponent's range for the current hand (ranges.py, Bayes' rule).

Chips put in this hand are worked out from public numbers only:

    contribution = starting_stack + profit_loss - stack

(profit_loss only changes when a hand is paid out, so starting_stack + profit_loss is
the player's stack at the start of the hand.)

If a hand ends before we see the table again (for example everyone folds to our
raise), the responses we were waiting for are worked out at the next hand from the
change in profit_loss: a player who folded lost exactly what they had already put in.
"""

from .opponents import OpponentModel
from .ranges import cap_top, full_range, keep_top, percentiles
from .state import BOARD_SIZE, STREETS

# How much "noise" (random play) we allow for when narrowing a range (see ranges.keep_top).
RAISE_NOISE = 0.10
CALL_NOISE = 0.15
# Passive actions remove part of the top of the range (those hands usually bet/raise).
CALL_CAP = 0.35
CHECK_CAP = 0.50


class SeatMemo:
    """What we remember about one seat from the last table we processed."""

    __slots__ = ("bet", "folded", "all_in", "contribution", "profit_loss", "dealt", "connected")

    def __init__(self, bet, folded, all_in, contribution, profit_loss, dealt, connected=True):
        self.bet = bet
        self.folded = folded
        self.all_in = all_in
        self.contribution = contribution
        self.profit_loss = profit_loss
        self.dealt = dealt
        self.connected = connected

    @classmethod
    def from_seat(cls, seat):
        return cls(seat.bet, seat.folded, seat.all_in, seat.contribution, seat.profit_loss,
                   seat.dealt, seat.connected)

    def same_as(self, seat):
        return (self.bet == seat.bet and self.folded == seat.folded and self.all_in == seat.all_in)


class HandState:
    """Our running picture of one hand."""

    def __init__(self, key, table, me):
        self.key = key
        self.me = me
        self.order = list(table.order)
        self.dealer = table.dealer
        self.big_blind = table.big_blind
        self.seats = {}
        self.phase = None
        self.turn = None
        self.level = 0
        self.pot = 0
        self.board = []
        self.ranges = {}            # opponent id -> 1326 weights
        self.pending = {}           # opponent id -> (situation, price, contribution, profit_loss)
        self.acted_level = {}       # street -> current bet right after our last action on it
        self.closed = False
        self.log = []               # (street, player, action, price) for tests and debugging

    def rotation(self, start, stop):
        """Seats from start (inclusive) going around to stop (exclusive). start == stop -> full circle."""
        if start not in self.order:
            return []
        n = len(self.order)
        i = self.order.index(start)
        out = []
        for offset in range(n):
            pid = self.order[(i + offset) % n]
            if offset > 0 and pid == stop:
                break
            out.append(pid)
        return out

    def first_actor_after(self, pid, predicate):
        if pid not in self.order:
            return None
        n = len(self.order)
        i = self.order.index(pid)
        for offset in range(1, n + 1):
            candidate = self.order[(i + offset) % n]
            if predicate(candidate):
                return candidate
        return None


class Tracker:
    def __init__(self, me, models, adaptive=True, narrow=True):
        self.me = me
        self.models = models            # shared dict: opponent id -> OpponentModel
        self.adaptive = adaptive
        self.narrow = narrow            # False = never narrow ranges (ablation study)
        self.match_id = 0
        self.last_hand_number = None
        self.last_hands_completed = None
        self.hand = None
        self.last_signature = None

    # ------------------------------------------------------------------ helpers

    def model(self, pid):
        model = self.models.get(pid)
        if model is None:
            model = OpponentModel(pid, adaptive=self.adaptive)
            self.models[pid] = model
        return model

    @staticmethod
    def signature(table):
        return (table.hand_number, table.hands_completed, table.phase, table.current_turn,
                table.current_bet, tuple((s.pid, s.bet, s.folded, s.all_in, s.stack)
                                         for s in table.seats.values()))

    # ----------------------------------------------------------------- main entry

    def observe(self, table):
        """Feed any state message. Repeated identical messages are ignored."""
        signature = self.signature(table)
        if signature == self.last_signature:
            return
        self.last_signature = signature

        new_match = (self.last_hand_number is not None and
                     (table.hand_number < self.last_hand_number or
                      table.hands_completed < self.last_hands_completed))
        if new_match:
            self.match_id += 1
        self.last_hand_number = table.hand_number
        self.last_hands_completed = table.hands_completed

        key = (self.match_id, table.hand_number)
        betting = table.phase in STREETS

        if self.hand is not None and self.hand.key != key:
            self._close_hand(self.hand, table, terminal=False, same_match=not new_match)
            self.hand = None

        if self.hand is None:
            if betting and table.hand_number > 0:
                self.hand = self._open_hand(key, table)
            return

        if self.hand.closed:
            return
        if betting:
            self._diff(self.hand, table)
        else:                      # SHOWDOWN or WAITING of the same hand (live server only)
            self._close_hand(self.hand, table, terminal=True, same_match=True)

    def after_our_action(self, table, action, amount):
        """Remember what we just did: the reopen rule and the responses we are waiting for."""
        hand = self.hand
        if hand is None:
            return
        me = table.seats[self.me]
        level = amount if action == "raise" else table.current_bet
        hand.acted_level[table.phase] = level
        if action == "fold":
            return
        added = (amount - me.bet) if action == "raise" else min(max(table.current_bet - me.bet, 0), me.stack)
        pot_after = table.pot + max(added, 0)
        preflop = table.phase == "PREFLOP"
        for pid, seat in table.seats.items():
            if pid == self.me or not seat.can_act or seat.bet >= level:
                continue
            to_call = min(level - seat.bet, seat.stack)
            price = to_call / (pot_after + to_call)
            if preflop:
                situation = "pf_open" if level <= table.big_blind else "pf_raised"
            else:
                situation = "post"
            hand.pending[pid] = (situation, price, seat.contribution, seat.profit_loss)

    # ------------------------------------------------------------- hand lifecycle

    def _open_hand(self, key, table):
        hand = HandState(key, table, self.me)
        me = table.seats.get(self.me)
        dead = me.hole if me is not None and me.hole else []
        for pid, seat in table.seats.items():
            if pid != self.me and seat.dealt:
                hand.ranges[pid] = full_range(dead)

        if table.phase != "PREFLOP":
            # We joined in the middle of a hand: start from what we see, no replay.
            self._sync(hand, table)
            return hand

        # Rebuild the table as it was right after the blinds, then replay up to now.
        sb, bb = table.small_blind_player, table.big_blind_player
        for pid, seat in table.seats.items():
            start_stack = table.starting_stack + seat.profit_loss
            bet = 0
            if seat.dealt and pid == sb:
                bet = min(table.small_blind, start_stack)
            if seat.dealt and pid == bb:
                bet = min(table.big_blind, start_stack)
            hand.seats[pid] = SeatMemo(bet, not seat.dealt, seat.dealt and bet > 0 and bet == start_stack,
                                       bet, seat.profit_loss, seat.dealt, seat.connected)
        hand.phase = "PREFLOP"
        hand.level = table.big_blind
        hand.pot = sum(m.bet for m in hand.seats.values())
        hand.board = []
        hand.turn = hand.first_actor_after(
            bb, lambda pid: hand.seats[pid].dealt and not hand.seats[pid].folded
            and not hand.seats[pid].all_in and hand.seats[pid].connected)
        self._diff(hand, table)
        return hand

    def _sync(self, hand, table):
        for pid, seat in table.seats.items():
            hand.seats[pid] = SeatMemo.from_seat(seat)
        hand.phase = table.phase
        hand.turn = table.current_turn
        hand.level = table.current_bet
        hand.pot = table.pot
        hand.board = list(table.board)

    def _close_hand(self, hand, table, terminal, same_match):
        """Resolve the responses we were still waiting for, then forget the hand."""
        if hand.closed:
            return
        hand.closed = True
        for pid, (situation, price, contribution, profit_loss) in hand.pending.items():
            seat = table.seats.get(pid)
            if seat is None:
                continue
            if terminal:
                folded = seat.folded
            elif same_match:
                folded = seat.profit_loss - profit_loss == -contribution
            else:
                continue
            self.model(pid).record_response(situation, price, not folded)
            hand.log.append((hand.phase, pid, "fold" if folded else "continue", price))
        hand.pending.clear()

    # --------------------------------------------------------------- the replay

    def _diff(self, hand, table):
        if table.phase == hand.phase:
            changed = any(not hand.seats[pid].same_as(seat) for pid, seat in table.seats.items()
                          if pid in hand.seats)
            if not changed and table.current_turn == hand.turn:
                return
            actors = hand.rotation(hand.turn, table.current_turn)
            self._replay(hand, table, actors, table.phase, hand.level, hand.pot)
        elif table.phase in STREETS and hand.phase in STREETS:
            streets_passed = STREETS.index(table.phase) - STREETS.index(hand.phase)
            if streets_passed <= 0:
                self._sync(hand, table)
                return
            tail_folded = self._replay_tail(hand, table, streets_passed)
            if streets_passed == 1:
                start_pot = table.pot - sum(seat.bet for seat in table.seats.values())
                for pid, seat in table.seats.items():
                    memo = hand.seats[pid]
                    memo.bet = 0
                    memo.folded = memo.folded or pid in tail_folded
                    memo.all_in = seat.all_in and seat.bet == 0
                    memo.contribution = seat.contribution - seat.bet

                def can_start(pid):
                    m = hand.seats[pid]
                    return m.dealt and not m.folded and not m.all_in and m.connected

                first = hand.first_actor_after(hand.dealer, can_start)
                actors = hand.rotation(first, table.current_turn) if first else []
                self._replay(hand, table, actors, table.phase, 0, start_pot)
        self._sync(hand, table)

    def _replay(self, hand, table, actors, street, level, pot):
        board = table.board[:BOARD_SIZE[street]]
        for pid in actors:
            memo = hand.seats.get(pid)
            seat = table.seats.get(pid)
            if memo is None or seat is None or not memo.dealt or memo.folded or memo.all_in:
                continue
            before, after = memo.bet, seat.bet
            facing = level - before
            price = facing / (pot + facing) if facing > 0 else 0.0
            if seat.folded:
                action = "fold"
            elif after > level:
                action = "raise"
            elif after > before:
                action = "call"
            elif facing <= 0:
                action = "check"
            else:
                continue                      # has not acted yet
            if pid != self.me:
                self._record(hand, pid, street, action, facing, price, level, board)
            if action == "raise":
                level = after
            if after > before:
                pot += after - before

    def _replay_tail(self, hand, table, streets_passed):
        """The end of the previous street, seen only through chip counts. Returns who folded there."""
        tail_folded = set()
        board = table.board[:BOARD_SIZE[hand.phase]]
        level, pot = hand.level, hand.pot
        for pid in hand.rotation(hand.turn, hand.turn):
            memo = hand.seats.get(pid)
            seat = table.seats.get(pid)
            if memo is None or seat is None or not memo.dealt or memo.folded or memo.all_in:
                continue
            added = seat.contribution - memo.contribution
            if streets_passed == 1:
                added -= seat.bet               # what they put in on the new street
            facing = level - memo.bet
            price = facing / (pot + facing) if facing > 0 else 0.0
            if seat.folded and added <= 0:
                if facing > 0:                  # otherwise they folded later, on the new street
                    tail_folded.add(pid)
                    if pid != self.me:
                        self._record(hand, pid, hand.phase, "fold", facing, price, level, board)
                continue
            if added <= 0:
                continue                        # checked, or had already acted
            final_bet = memo.bet + added
            if streets_passed == 1 and final_bet > level:
                action = "raise"                # only possible for the player who acted at hand.turn
            else:
                action = "call"
            if pid != self.me:
                self._record(hand, pid, hand.phase, action, facing, price, level, board)
            if action == "raise":
                level = final_bet
            pot += added
        return tail_folded

    def _record(self, hand, pid, street, action, facing, price, level_before, board):
        model = self.model(pid)
        hand.pending.pop(pid, None)
        hand.log.append((street, pid, action, round(price, 3)))
        if street == "PREFLOP":
            situation = "pf_open" if level_before <= hand.big_blind else "pf_raised"
            response_situation = situation
        else:
            situation = "post_facing" if facing > 0 else "post_open"
            response_situation = "post"
        if facing > 0:
            model.record_response(response_situation, price, action != "fold")
        model.record_aggression(situation, action == "raise")

        if action == "fold" or not self.narrow:
            return
        weights = hand.ranges.get(pid)
        if weights is None:
            return
        u = percentiles(weights, board)
        aggression = model.aggression_frequency(situation)
        if action == "raise":
            keep_top(weights, u, aggression, RAISE_NOISE)
        elif action == "call":
            keep_top(weights, u, model.continue_probability(response_situation, price), CALL_NOISE)
            cap_top(weights, u, aggression, CALL_CAP)
        elif action == "check":
            cap_top(weights, u, aggression, CHECK_CAP)
