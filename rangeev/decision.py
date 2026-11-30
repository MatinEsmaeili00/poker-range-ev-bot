"""
Pick the action with the highest expected value (EV), in chips, from this moment on.

Folding is worth 0 (chips already in the pot are gone either way). For the other actions:

    check      EV = R * equity * pot
    call       EV = R * equity * (pot + call) - call
    raise to T EV = average over the simulated deals of
                   * everyone folds   -> + pot                       (we take it now)
                   * someone calls    -> R * share * final_pot - our_chips

Who folds in each simulated deal comes from the opponent model: an opponent offered
price p continues with probability c(p) (opponents.py), and the ones who continue are
the STRONGEST c(p) of their range. So in a deal where an opponent was dealt a hand in
the bottom 1 - c(p) of their range, they fold to this bet; otherwise they call.
This counts fold equity and the fact that callers are stronger than the whole range.

R ("realization") is a small discount for streets still to come: equity assumes the
hand is checked down, but in a real hand we will sometimes fold the best hand later.
It is 1.0 on the river and whenever the action puts us (or everyone) all in.
"""

from .equity import equity
from .ranges import percentiles

REALIZATION = {"PREFLOP": 0.90, "FLOP": 0.93, "TURN": 0.96, "RIVER": 1.0}
IN_POSITION_BONUS = 0.03
# Raise sizes, as a fraction of the pot after we call (a "pot-sized" raise is 1.0).
RAISE_FRACTIONS = (0.5, 0.75, 1.0, 1.5, 2.5)
# A raise must beat the best passive option by this share of the pot. It keeps the bot
# from choosing a raise just because one Monte Carlo estimate came out a bit high.
RAISE_MARGIN = 0.02


class Opponent:
    """An opponent still in the hand, as the decision needs it."""

    __slots__ = ("pid", "bet", "stack", "can_act", "weights", "model", "u")

    def __init__(self, pid, bet, stack, can_act, weights, model):
        self.pid = pid
        self.bet = bet
        self.stack = stack
        self.can_act = can_act
        self.weights = weights
        self.model = model
        self.u = None


def raise_targets(current_bet, minimum_raise, my_bet, my_stack, pot):
    """Legal raise targets (total street bet) we will consider."""
    high = my_bet + my_stack
    if high <= current_bet:
        return []
    low = current_bet + minimum_raise
    if high < low:
        return [high]                       # only a short all-in is possible
    to_call = current_bet - my_bet
    targets = set()
    for fraction in RAISE_FRACTIONS:
        if current_bet == 0:
            target = fraction * pot
        else:
            target = current_bet + fraction * (pot + to_call)
        targets.add(int(min(max(round(target), low), high)))
    targets.add(high)
    return sorted(targets)


def choose(table, me, opponents, showdowns, in_position, can_raise):
    """
    Returns (action, amount, evs) where evs maps each option to its estimated EV.
    action is "fold", "check", "call" or "raise"; amount is the raise target (else 0).
    """
    street = table.phase
    pot = table.pot
    to_call = max(table.current_bet - me.bet, 0)
    my_cap = me.bet + me.stack
    realization = REALIZATION[street]
    if in_position and street != "RIVER":
        realization += IN_POSITION_BONUS
    nobody_can_act = not any(o.can_act for o in opponents)

    board = table.board
    for o in opponents:
        o.u = percentiles(o.weights, board)
    n = showdowns.count
    us = [[opponents[i].u[combos[i]] for i in range(len(opponents))] for combos in showdowns.opp_combos]

    eq = equity(showdowns)
    evs = {}
    if to_call == 0:
        evs["check"] = realization * eq * pot
    else:
        add = min(to_call, me.stack)
        effective_pot = pot - sum(max(0, o.bet - my_cap) for o in opponents)
        r = 1.0 if (add == me.stack or nobody_can_act) else realization
        evs["call"] = r * eq * (effective_pot + add) - add
        evs["fold"] = 0.0

    raise_evs = {}
    if can_raise:
        preflop = street == "PREFLOP"
        for target in raise_targets(table.current_bet, table.minimum_raise, me.bet, me.stack, pot):
            my_add = target - me.bet
            pot_after = pot + my_add
            thresholds, adds, caps = [], [], []
            everyone_all_in = True
            for o in opponents:
                if o.can_act and o.bet < target:
                    call_amount = min(target - o.bet, o.stack)
                    price = call_amount / (pot_after + call_amount)
                    situation = "pf_raised" if preflop else "post"
                    thresholds.append(1.0 - o.model.continue_probability(situation, price))
                    adds.append(call_amount)
                    caps.append(o.bet + call_amount)
                    if o.stack > target - o.bet:
                        everyone_all_in = False
                else:                               # already all in: stays to showdown
                    thresholds.append(-1.0)
                    adds.append(0)
                    caps.append(o.bet)
            r = 1.0 if (target == my_cap or everyone_all_in) else realization
            k = len(opponents)
            total = 0.0
            my_bet = me.bet
            for s in range(n):
                uu = us[s]
                best = -1
                ties = 0
                extra = 0
                cap = 0
                anyone = False
                scores = showdowns.opp_scores[s]
                for i in range(k):
                    if uu[i] >= thresholds[i]:
                        anyone = True
                        extra += adds[i]
                        if caps[i] > cap:
                            cap = caps[i]
                        score = scores[i]
                        if score > best:
                            best, ties = score, 1
                        elif score == best:
                            ties += 1
                if not anyone:
                    total += pot
                    continue
                effective_add = (target if cap >= target else max(cap, my_bet)) - my_bet
                mine = showdowns.my_scores[s]
                if mine > best:
                    total += r * (pot + effective_add + extra) - effective_add
                elif mine == best:
                    total += r * (pot + effective_add + extra) / (ties + 1) - effective_add
                else:
                    total -= effective_add
            raise_evs[target] = total / n

    best_action, best_amount = ("check", 0) if to_call == 0 else ("fold", 0)
    best_ev = evs.get("check", 0.0)
    if to_call > 0 and evs["call"] > best_ev:
        best_action, best_ev = "call", evs["call"]
    passive_ev = best_ev
    margin = RAISE_MARGIN * max(pot, table.big_blind)
    for target, ev in raise_evs.items():
        if ev - margin > max(best_ev, passive_ev):
            best_action, best_amount, best_ev = "raise", target, ev - margin
            best_ev = ev - margin
    for target, ev in raise_evs.items():
        evs[f"raise {target}"] = ev
    evs["_equity"] = eq
    return best_action, best_amount, evs
