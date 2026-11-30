"""
Hand ranges: a weight for each of the 1326 two-card hands an opponent might hold.

A range starts flat (every hand equally likely). Each time the opponent acts, the
weights are multiplied by how likely that action is with each hand (Bayes' rule):

    new weight(hand) = old weight(hand) * P(action | hand)

P(action | hand) comes from one assumption plus the opponent's measured frequencies:

    "A player who takes an action with frequency f takes it with the strongest f of
     the hands they can hold."

So if a player raises 5% of the time, a raise keeps the top 5% of their current range.
The cut is soft (a sigmoid), and a small floor keeps every hand possible, so a
player who bluffs or plays randomly can't make the model completely wrong.

"Strongest" needs an order of hands:
  * before the flop: all-in equity against a random hand (rangeev/preflop_data.py)
  * after the flop:  how the hand ranks on this board right now, plus a bonus for
    flush and straight draws (on the flop and turn)
"""

import math
from functools import lru_cache

from .cards import COMBOS, NUM_COMBOS, combo_class
from .evaluator import (CARD_BIT, CARD_SUIT, FLUSH, STRAIGHT_HIGH, category_of,
                        evaluate_with, prepare_board)
from .preflop_data import PREFLOP_EQUITY

PREFLOP_STRENGTH = [PREFLOP_EQUITY[combo_class(a, b)] for a, b in COMBOS]

# Draw bonuses added to the made-hand percentile (flop, turn). A draw is worth less
# on the turn because only one card is left to come.
DRAW_BONUS = {
    3: {"flush": 0.22, "open_ended": 0.14, "gutshot": 0.05},
    4: {"flush": 0.14, "open_ended": 0.08, "gutshot": 0.03},
}

SIGMOID_WIDTH = 0.06


def full_range(dead=()):
    """Flat range: weight 1 for every hand, 0 for hands that use a known card."""
    weights = [1.0] * NUM_COMBOS
    dead = set(dead)
    for i, (a, b) in enumerate(COMBOS):
        if a in dead or b in dead:
            weights[i] = 0.0
    return weights


def _straight_outs(mask):
    """Ranks that would complete a straight when added to this 13-bit rank mask."""
    outs = 0
    for r in range(13):
        if not mask >> r & 1 and STRAIGHT_HIGH[mask | 1 << r]:
            outs |= 1 << r
    return outs


_OUTS_CACHE = {}


def straight_outs(mask):
    outs = _OUTS_CACHE.get(mask)
    if outs is None:
        outs = _straight_outs(mask)
        _OUTS_CACHE[mask] = outs
    return outs


@lru_cache(maxsize=64)
def board_strength(board):
    """
    board: tuple of 0, 3, 4 or 5 card ints.
    Returns (strength, order):
      strength[i] = a score for hand i (higher = stronger), -1 if it uses a board card
      order       = valid hand indexes sorted weakest -> strongest
    """
    if not board:
        strength = PREFLOP_STRENGTH
    else:
        board_set = set(board)
        prepared = prepare_board(board)
        valid = [i for i, (a, b) in enumerate(COMBOS) if a not in board_set and b not in board_set]
        made = {i: evaluate_with(prepared, *COMBOS[i]) for i in valid}

        # Made-hand percentile: the fraction of possible hands this one beats (ties count half).
        ranked = sorted(valid, key=made.__getitem__)
        percentile = {}
        start = 0
        count = len(ranked)
        while start < count:
            end = start
            value = made[ranked[start]]
            while end < count and made[ranked[end]] == value:
                end += 1
            p = (start + (end - start) / 2) / count
            for k in range(start, end):
                percentile[ranked[k]] = p
            start = end

        strength = [-1.0] * NUM_COMBOS
        bonus = DRAW_BONUS.get(len(board))
        if bonus:
            suit_counts = [0, 0, 0, 0]
            board_mask = 0
            for c in board:
                suit_counts[CARD_SUIT[c]] += 1
                board_mask |= CARD_BIT[c]
            board_outs = straight_outs(board_mask)
        for i in valid:
            score = percentile[i]
            if bonus:
                a, b = COMBOS[i]
                category = category_of(made[i])
                if category < FLUSH:
                    sa, sb = CARD_SUIT[a], CARD_SUIT[b]
                    if suit_counts[sa] + 1 + (sb == sa) == 4 or suit_counts[sb] + 1 + (sa == sb) == 4:
                        score += bonus["flush"]
                mask = board_mask | CARD_BIT[a] | CARD_BIT[b]
                if not STRAIGHT_HIGH[mask]:
                    own_outs = bin(straight_outs(mask) & ~board_outs).count("1")
                    if own_outs >= 2:
                        score += bonus["open_ended"]
                    elif own_outs == 1:
                        score += bonus["gutshot"]
            strength[i] = score
    order = sorted((i for i in range(NUM_COMBOS) if strength[i] >= 0), key=strength.__getitem__)
    return strength, order


def percentiles(weights, board):
    """
    Where each hand sits inside this weighted range, from 0 (weakest) to 1 (strongest).
    Hands with the same strength share one value. Hands with zero weight get a value
    too (where they would sit), which is what Bayes' rule needs.
    """
    strength, order = board_strength(tuple(board))
    total = 0.0
    for i in order:
        total += weights[i]
    u = [0.0] * NUM_COMBOS
    if total <= 0:
        return u
    cumulative = 0.0
    k = 0
    n = len(order)
    while k < n:
        end = k
        group_weight = 0.0
        value = strength[order[k]]
        while end < n and strength[order[end]] == value:
            group_weight += weights[order[end]]
            end += 1
        mid = (cumulative + group_weight / 2) / total
        for j in range(k, end):
            u[order[j]] = mid
        cumulative += group_weight
        k = end
    return u


def _sigmoid(x):
    if x < -30:
        return 0.0
    if x > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def keep_top(weights, u, fraction, noise):
    """
    Bayes update for an action taken with frequency `fraction`.

    Model of the opponent: with probability 1 - noise they play "by strength" (take the
    action exactly with the top `fraction` of their range); with probability `noise`
    they take it at random, at the same overall frequency. So

        P(action | hand) = (1 - noise) * [hand in top fraction] + noise * fraction

    (the cut is a smooth sigmoid instead of a hard step). With noise = 0.1, about 10%
    of the range left after the update is "anything", which protects against bluffs.
    """
    fraction = min(max(fraction, 0.01), 1.0)
    if fraction >= 0.999:
        return
    cut = 1.0 - fraction
    floor = noise * fraction
    keep = 1.0 - noise
    for i in range(NUM_COMBOS):
        w = weights[i]
        if w > 0.0:
            weights[i] = w * (floor + keep * _sigmoid((u[i] - cut) / SIGMOID_WIDTH))


def cap_top(weights, u, fraction, strength):
    """
    Bayes update for a passive action (check or call): the top `fraction` of the range
    would usually have bet or raised, so those hands lose up to `strength` of their weight.
    """
    if fraction <= 0.0 or strength <= 0.0:
        return
    cut = 1.0 - min(fraction, 1.0)
    for i in range(NUM_COMBOS):
        w = weights[i]
        if w > 0.0:
            weights[i] = w * (1.0 - strength * _sigmoid((u[i] - cut) / SIGMOID_WIDTH))
