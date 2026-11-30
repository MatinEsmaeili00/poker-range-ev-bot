"""RangeEV bot: Bayesian opponent ranges + expected-value action choice."""

import random

from .decision import Opponent, choose
from .equity import simulate
from .ranges import full_range
from .state import read_table
from .tracker import Tracker


class RangeEVBot:
    def __init__(self, player_id, sims=400, seed=None, adaptive=True, narrow=True):
        self.player_id = player_id
        self.sims = sims
        self.rng = random.Random(seed)
        self.models = {}
        self.tracker = Tracker(player_id, self.models, adaptive=adaptive, narrow=narrow)

    def observe(self, payload):
        table = read_table(payload)
        self.tracker.observe(table)
        return table

    def decide(self, payload):
        table = self.observe(payload)
        try:
            action, amount = self._decide(table)
        except Exception:
            action, amount = self._safe(table)
        self.tracker.after_our_action(table, action, amount)
        return action, (int(amount) if action == "raise" else 0)

    def _safe(self, table):
        me = table.seats[self.player_id]
        return ("check", 0) if me.bet == table.current_bet else ("fold", 0)

    def _decide(self, table):
        me = table.seats[self.player_id]
        if table.current_turn != self.player_id or not me.hole:
            return self._safe(table)
        hand = self.tracker.hand
        opponents = []
        for pid in table.order:
            seat = table.seats[pid]
            if pid == self.player_id or not seat.dealt or seat.folded:
                continue
            weights = hand.ranges.get(pid) if hand else None
            if weights is None:
                weights = full_range(me.hole)
            opponents.append(Opponent(pid, seat.bet, seat.stack, seat.can_act, weights,
                                      self.tracker.model(pid)))
        if not opponents:
            return self._safe(table)

        # Position: last live player after the dealer acts last after the flop.
        live = [pid for pid in table.order if table.seats[pid].dealt and not table.seats[pid].folded]
        if table.dealer in table.order:
            d = table.order.index(table.dealer)
            rotated = table.order[d + 1:] + table.order[:d + 1]
            live = [pid for pid in rotated if pid in live]
        in_position = bool(live) and live[-1] == self.player_id

        acted = hand.acted_level.get(table.phase) if hand else None
        reopen_blocked = acted is not None and acted > 0 and table.current_bet - acted < table.minimum_raise
        can_raise = (me.stack > 0 and not me.all_in and not reopen_blocked
                     and any(o.can_act for o in opponents)
                     and me.bet + me.stack > table.current_bet)

        showdowns = simulate(me.hole, table.board, [o.weights for o in opponents], self.sims, self.rng)
        action, amount, _ = choose(table, me, opponents, showdowns, in_position, can_raise)
        return action, amount
