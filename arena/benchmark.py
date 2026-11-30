"""
Benchmark RangeEV against the old Monte Carlo bot on the UNCHANGED poker-simulator.

    python -m arena.benchmark --sim-path ../poker-simulator --hands 1000 --seeds 1,2,3

Builds each table itself and drives poker-simulator's Simulator class as-is (no file of
the simulator or the official engine is modified or monkey-patched).
"""

import argparse
import multiprocessing
import os
import sys

DEFAULT_OPPONENTS = "calling_station,maniac,nit,random_bot,mirror"


class RangeEVPlayer:
    def __init__(self, player_id, sims, seed):
        from rangeev.bot import RangeEVBot
        self.player_id = player_id
        self.strategy_name = "rangeev"
        self.bot = RangeEVBot(player_id, sims=sims, seed=seed)

    def decide(self, payload):
        return self.bot.decide(payload)


def run(job):
    sim_path, hero, opponents, hands, seed, sims = job
    sys.path.insert(0, sim_path)
    from testing.adapters import make_bot
    from testing.simulator import Simulator
    if hero == "rangeev":
        bots = [RangeEVPlayer("P1-rangeev", sims, seed)]
    else:
        bots = [make_bot("P1-" + hero, hero, sims)]
    for seat in range(2, 7):
        name = opponents[(seat - 2) % len(opponents)]
        bots.append(make_bot(f"P{seat}-{name}", name, sims))
    sim = Simulator(bots, seed=seed)
    sim.run(hands)
    h = sim.stats[bots[0].player_id]
    return (hero, ",".join(opponents), seed, h.hands_played, h.net_profit,
            h.bb_per_100(20), h.illegal_actions, h.errors, h.avg_decision_ms(), h.max_decision_time * 1000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim-path", default=os.environ.get("POKER_SIMULATOR_PATH", "../poker-simulator"))
    p.add_argument("--hands", type=int, default=1000)
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--opponents", default=DEFAULT_OPPONENTS)
    p.add_argument("--vs-each", action="store_true")
    a = p.parse_args()
    sim_path = os.path.abspath(a.sim_path)
    seeds = [int(s) for s in a.seeds.split(",")]
    tables = [[o] for o in a.opponents.split(",")] if a.vs_each else [a.opponents.split(",")]
    jobs = [(sim_path, hero, t, a.hands, s, a.sims) for hero in ("montecarlo", "rangeev")
            for t in tables for s in seeds]
    with multiprocessing.Pool(min(len(jobs), os.cpu_count())) as pool:
        rows = pool.map(run, jobs)
    print(f"{'hero':<11}{'opponents':<45}{'seed':>5}{'hands':>7}{'net':>9}{'bb/100':>9}"
          f"{'illegal':>8}{'errors':>7}{'avg ms':>8}{'max ms':>8}")
    for r in rows:
        print(f"{r[0]:<11}{r[1]:<45}{r[2]:>5}{r[3]:>7}{r[4]:>+9}{r[5]:>+9.1f}{r[6]:>8}{r[7]:>7}{r[8]:>8.1f}{r[9]:>8.1f}")
    print("\nMean bb/100 per hero and table:")
    for hero in ("montecarlo", "rangeev"):
        for t in tables:
            vals = [r[5] for r in rows if r[0] == hero and r[1] == ",".join(t)]
            print(f"  {hero:<11} {','.join(t):<45} {sum(vals) / len(vals):+8.1f}")


if __name__ == "__main__":
    main()
