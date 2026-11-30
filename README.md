# poker-range-ev-bot

A new Texas Hold'em bot for LSU CSC 4444, built on a **different algorithm** from the team's
Monte Carlo bot. It is tested on the **unchanged** [poker-simulator](https://github.com/MatinEsmaeili00/poker-simulator)
(which runs the official class engine `binaya07/ai-poker-server` at commit `23ebed7`).
No simulator or server code was changed or monkey-patched: `arena/benchmark.py` builds the
tables and drives the simulator's own `Simulator` class.

## Result (first benchmark)

Standard table from the simulator README: hero + calling_station, maniac, nit, random_bot,
mirror. 6 players, 1000 chips, 10/20 blinds, 1,000 hands per seed, seeds 1-6, 200 Monte
Carlo samples. Both heroes get the **same cards** on each seed.

| Seed | Old bot (`montecarlo`) bb/100 | New bot (`rangeev`) bb/100 |
|---|---|---|
| 1 | +20.3 | +11.7 |
| 2 | −17.9 | **+122.1** |
| 3 | +136.0 | +137.1 |
| 4 | −71.0 | **+151.4** |
| 5 | −6.6 | **+225.0** |
| 6 | −40.4 | **+67.6** |
| **Mean** | **+3.4** | **+119.1** |

Illegal actions: 0 for both. Errors: 0 for both. Average decision time: 7-9 ms (new) vs
12-15 ms (old); the slowest new-bot decision was 117 ms (server limit is 5 s).

Caveat: 6,000 hands per bot is still a small sample for poker. The new bot won or tied on
every seed, but run more seeds (`--seeds 1,...,20 --hands 2000`) and the `--vs-each` mode
before trusting the exact size of the gap.

## The old algorithm and why it loses

`bot/` in the team repo: estimate equity by dealing every opponent a **random** hand
(Monte Carlo), then compare it with pot odds using fixed thresholds.

Measured weaknesses (from the simulator README): it beats loose players but **loses to tight
ones** (nit −119 bb/100, mirror_tight −79). The reason is the random-hand assumption: when a
nit raises, the nit holds a premium hand, but the old bot still computes equity against a
random hand, so it calls and pays them off. It also never steals blinds from players who fold
too much, and its bet sizes don't depend on who it is playing.

## The new algorithm: Bayesian ranges + expected value

1. **Opponent model (`rangeev/opponents.py`).** For each opponent it learns, from what they
   actually do: how often they raise in 4 situations (Beta posteriors), and how often they
   continue (call/raise) against a bet of a given price (Bayesian logistic regression). Priors
   describe a "typical" bot; data takes over after a few dozen hands.
2. **Action tracker (`rangeev/tracker.py`).** The server sends no action list, and in the
   simulator a bot only sees the table on its own turn. The tracker replays the betting in
   seat order from the changes in each player's bet, fold flag and chips
   (`contribution = starting_stack + profit_loss - stack`). On the live server it also uses
   the message sent after every action.
3. **Ranges with Bayes' rule (`rangeev/ranges.py`).** Each opponent has a weight for all 1,326
   possible hands. After every action: `new weight = old weight × P(action | hand)`, assuming
   a player who raises with frequency f raises with the strongest f of their range (soft cut,
   plus a 10-15% "noise" share for bluffs and random play).
4. **Weighted Monte Carlo (`rangeev/equity.py`).** Opponents are dealt hands **from their
   ranges**, not at random, and every simulated showdown is kept.
5. **Expected value (`rangeev/decision.py`).** For fold, check, call and 6 raise sizes it
   computes the EV in chips, including **fold equity**: in each simulated deal, opponents in
   the bottom part of their range fold to the bet and the strong part calls. It picks the
   highest EV.
6. **Fast evaluator (`rangeev/evaluator.py`).** Lookup tables: 0.3 µs per hand vs 6.9 µs for
   treys (about 20× faster). It matched the official engine's ranking on 9,000 random 5, 6
   and 7-card hands (0 mismatches).
7. **Legal by construction.** It handles the engine's rule that a short all-in does not
   reopen raising (the old bot's known bug that turned into folds).

The same code automatically plays differently by opponent: it steals blinds from nits and
folds to their raises, value-bets big against calling stations and never bluffs them, and
calls maniacs wide.

## Why this algorithm and not another

| Option | Why not chosen (for this project) |
|---|---|
| Keep Monte Carlo vs random hands, tune thresholds | Doesn't fix the cause: opponents' hands aren't random once they act. |
| CFR / game-theory equilibrium (like Libratus/Pluribus) | 6-player no-limit is far too big to solve without heavy abstraction and days of compute. An equilibrium also doesn't exploit weak, fixed bots, which is where the chips are in a class tournament. |
| Reinforcement learning / neural network | Needs a lot of training, easily overfits to the 9 test bots, is hard to debug and explain, and adds big dependencies. |
| Hand-strength rule tables (Sklansky/Chen) | Simple but doesn't adapt to opponents or bet sizes. |
| **Opponent modeling + Bayesian ranges + EV (chosen)** | A standard, explainable AI approach (as in the University of Alberta's Poki bot): probability, Bayes' rule, Monte Carlo and decision theory. It adapts per opponent, needs no training, and runs in milliseconds with no third-party packages. |

## Run it

```powershell
git clone https://github.com/MatinEsmaeili00/poker-simulator.git
cd poker-simulator; python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m testing.get_engine; cd ..
git clone <this repo>; cd poker-range-ev-bot
..\poker-simulator\.venv\Scripts\python.exe -m arena.benchmark --sim-path ..\poker-simulator --hands 1000 --seeds 1,2,3,4,5,6
..\poker-simulator\.venv\Scripts\python.exe -m arena.benchmark --sim-path ..\poker-simulator --vs-each --opponents calling_station,fold_bot,maniac,mirror,mirror_loose,mirror_tight,nit,random_bot,stab_bot
```

Use the bot in your own code: `RangeEVBot(player_id).decide(state_payload) -> (action, amount)`.
`tools/build_preflop_table.py` regenerates the preflop hand-strength table.

## Not done yet (honest status)

Built and first-benchmarked in one session. Still to do: unit tests for the tracker and
evaluator in `tests/`, the `--vs-each` and head-to-head (new vs old at one table) runs,
an ablation study (no learning / no range narrowing), a WebSocket client and a smoke test on
the live official server, and using revealed showdown cards (live server only) to learn how
often each opponent bluffs.
