"""
Weighted Monte Carlo: deal opponents hands FROM THEIR RANGES, finish the board, and
keep every simulated showdown.

The old bot dealt opponents completely random hands. Here each opponent's two cards are
drawn with probability proportional to their range weights, so a nit who re-raised is
dealt mostly big pairs, and a maniac is dealt anything.

Instead of returning one equity number, the sampler keeps for each simulated deal:
    my_score            our hand value at showdown
    opp_scores[i]       opponent i's hand value at showdown
    opp_combos[i]       which two cards opponent i was dealt
That lets decision.py ask "what is my equity if only the opponents who would CALL a
bet of this size stay in?" for every bet size, from ONE set of samples.
"""

from bisect import bisect_right

from .cards import COMBOS, NUM_COMBOS
from .evaluator import evaluate_with, prepare_board


class Showdowns:
    __slots__ = ("my_scores", "opp_scores", "opp_combos", "count")

    def __init__(self, my_scores, opp_scores, opp_combos):
        self.my_scores = my_scores
        self.opp_scores = opp_scores
        self.opp_combos = opp_combos
        self.count = len(my_scores)


def _sampler(weights, dead):
    """Cumulative weights over the hands that don't use a dead card."""
    index, cumulative = [], []
    total = 0.0
    for i in range(NUM_COMBOS):
        w = weights[i]
        if w > 0.0:
            a, b = COMBOS[i]
            if a in dead or b in dead:
                continue
            total += w
            index.append(i)
            cumulative.append(total)
    if not index:                      # should not happen; fall back to any legal hand
        for i, (a, b) in enumerate(COMBOS):
            if a not in dead and b not in dead:
                total += 1.0
                index.append(i)
                cumulative.append(total)
    return index, cumulative, total


def simulate(hole, board, ranges, samples, rng):
    """
    hole: our 2 cards; board: 0-5 cards; ranges: one weight list per opponent still in the hand.
    Returns a Showdowns object with `samples` simulated deals.
    """
    dead = set(hole) | set(board)
    samplers = [_sampler(weights, dead) for weights in ranges]
    need = 5 - len(board)
    base_taken = [False] * 52
    for c in dead:
        base_taken[c] = True
    a0, b0 = hole
    random = rng.random
    my_scores = [0] * samples
    opp_scores = [None] * samples
    opp_combos = [None] * samples
    board = list(board)

    for s in range(samples):
        taken = base_taken[:]
        combos = []
        for index, cumulative, total in samplers:
            last = len(index) - 1
            for _ in range(40):
                j = bisect_right(cumulative, random() * total)
                combo = index[j if j <= last else last]
                a, b = COMBOS[combo]
                if not taken[a] and not taken[b]:
                    break
            else:                       # unlucky card clashes: take the first free hand
                for combo in index:
                    a, b = COMBOS[combo]
                    if not taken[a] and not taken[b]:
                        break
            taken[a] = taken[b] = True
            combos.append(combo)

        full = board[:]
        for _ in range(need):
            c = int(random() * 52)
            while taken[c]:
                c = int(random() * 52)
            taken[c] = True
            full.append(c)

        prepared = prepare_board(full)
        my_scores[s] = evaluate_with(prepared, a0, b0)
        opp_scores[s] = [evaluate_with(prepared, *COMBOS[combo]) for combo in combos]
        opp_combos[s] = combos

    return Showdowns(my_scores, opp_scores, opp_combos)


def equity(showdowns):
    """Plain equity against every opponent in the sample (win = 1, tie = split)."""
    total = 0.0
    for my, scores in zip(showdowns.my_scores, showdowns.opp_scores):
        best = max(scores) if scores else -1
        if my > best:
            total += 1.0
        elif my == best:
            total += 1.0 / (1 + scores.count(best))
    return total / max(showdowns.count, 1)
