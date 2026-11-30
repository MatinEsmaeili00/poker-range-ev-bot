"""
Opponent model: what we have learned about each opponent, as probabilities.

Everything starts from a prior (what a "typical" bot does) and moves toward the
opponent's real behaviour as observations come in (Bayesian updating). After a few
dozen hands the data dominates, so the same bot plays very differently against a
nit, a calling station and a maniac.

Two kinds of numbers are kept per opponent:

1. Aggression frequencies (Beta posteriors): how often they bet or raise when they
   have the chance, in four situations:
       pf_open      preflop, nobody has raised yet (includes the big blind's option)
       pf_raised    preflop, facing a raise
       post_open    after the flop, nobody has bet yet on this street
       post_facing  after the flop, facing a bet

2. Continue probabilities (Bayesian logistic regression): the chance they call or
   raise instead of folding, as a function of the price they are offered:

       price = to_call / (pot + to_call)       (0.25 = half-pot bet, 0.33 = pot bet, ~0.5 = huge overbet)

       P(continue | price) = sigmoid(alpha - SLOPE * (price - 0.33))

   SLOPE is fixed (bigger bets get folded more often), and alpha is learned per
   opponent and situation (pf_open, pf_raised, post). Learning one number per situation
   makes every observation useful for every bet size we might choose.
"""

import math

SLOPE = 5.0            # change in log-odds of continuing per unit of price
PRICE_CENTER = 0.33
ALPHA_PRIOR_SD = 1.5   # how far an opponent can be from the prior before data is needed
MAX_OBSERVATIONS = 600 # keep the most recent observations per situation

# Typical-bot priors.
AGGRESSION_PRIORS = {           # (prior mean, prior strength in observations)
    "pf_open": (0.12, 8.0),
    "pf_raised": (0.08, 8.0),
    "post_open": (0.35, 8.0),
    "post_facing": (0.10, 8.0),
}
CONTINUE_PRIORS = {             # (reference price, P(continue) at that price)
    "pf_open": (0.40, 0.30),    # calling the big blind = playing the hand at all
    "pf_raised": (0.38, 0.35),
    "post": (0.30, 0.55),
}


def _logit(p):
    return math.log(p / (1.0 - p))


def _sigmoid(x):
    if x < -30:
        return 0.0
    if x > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


class BetaFrequency:
    """A frequency with a Beta prior: (hits + strength * prior) / (trials + strength)."""

    def __init__(self, prior_mean, strength):
        self.prior_mean = prior_mean
        self.strength = strength
        self.hits = 0
        self.trials = 0

    def add(self, hit):
        self.trials += 1
        if hit:
            self.hits += 1

    @property
    def mean(self):
        return (self.hits + self.strength * self.prior_mean) / (self.trials + self.strength)


class ContinueModel:
    """P(continue | price) = sigmoid(alpha - SLOPE * (price - PRICE_CENTER)), alpha fitted by MAP."""

    def __init__(self, reference_price, reference_continue):
        self.alpha_prior = _logit(reference_continue) + SLOPE * (reference_price - PRICE_CENTER)
        self.alpha = self.alpha_prior
        self.observations = []          # (price, continued) pairs, most recent last
        self._dirty = False

    def add(self, price, continued):
        self.observations.append((min(max(price, 0.0), 0.6), 1.0 if continued else 0.0))
        if len(self.observations) > MAX_OBSERVATIONS:
            del self.observations[: len(self.observations) - MAX_OBSERVATIONS]
        self._dirty = True

    def _fit(self):
        """Newton's method on the 1-D log-posterior (logistic likelihood + Gaussian prior)."""
        alpha = self.alpha
        inv_var = 1.0 / (ALPHA_PRIOR_SD ** 2)
        offsets = [SLOPE * (price - PRICE_CENTER) for price, _ in self.observations]
        outcomes = [y for _, y in self.observations]
        for _ in range(25):
            gradient = -(alpha - self.alpha_prior) * inv_var
            curvature = -inv_var
            for offset, y in zip(offsets, outcomes):
                p = _sigmoid(alpha - offset)
                gradient += y - p
                curvature -= p * (1.0 - p)
            step = gradient / curvature
            alpha -= max(-2.0, min(2.0, step))
            if abs(step) < 1e-6:
                break
        self.alpha = alpha
        self._dirty = False

    def probability(self, price):
        if self._dirty:
            self._fit()
        return _sigmoid(self.alpha - SLOPE * (price - PRICE_CENTER))

    @property
    def count(self):
        return len(self.observations)


class OpponentModel:
    """Everything we know about one opponent (kept across hands and matches)."""

    def __init__(self, player_id, adaptive=True):
        self.player_id = player_id
        self.adaptive = adaptive        # False = never learn (used for the ablation study)
        self.aggression = {name: BetaFrequency(*prior) for name, prior in AGGRESSION_PRIORS.items()}
        self.continuing = {name: ContinueModel(*prior) for name, prior in CONTINUE_PRIORS.items()}
        self.actions_seen = 0

    def record_aggression(self, situation, raised):
        if self.adaptive:
            self.aggression[situation].add(raised)

    def record_response(self, situation, price, continued):
        if self.adaptive:
            self.continuing[situation].add(price, continued)

    def aggression_frequency(self, situation):
        return self.aggression[situation].mean

    def continue_probability(self, situation, price):
        return self.continuing[situation].probability(price)

    def summary(self):
        """Short readable description (for logs and the docs)."""
        parts = [f"{name}={freq.mean:.2f}({freq.trials})" for name, freq in self.aggression.items()]
        parts += [f"cont_{name}@0.33={model.probability(0.33):.2f}({model.count})"
                  for name, model in self.continuing.items()]
        return f"{self.player_id}: " + " ".join(parts)
