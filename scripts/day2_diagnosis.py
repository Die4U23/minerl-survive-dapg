"""Measure frozen mock checkpoints without teacher intervention or updates."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from mc_rl.features import VECTOR_NAMES
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint
from scripts.check_mock_dagger import free_play
from scripts.check_route1_mock import TEST

SKILLS = ("log", "crafting_table", "tool", "food", "meal", "sealed", "lit")
COL = {n: (i, scale) for i, (n, scale) in enumerate(VECTOR_NAMES)}


def sealed_wait(data):
    v = data["vec"]
    i, scale = COL["ticks"]
    late = np.rint(v[:, i] * scale) >= 10800
    wait = np.isin(data["labels"], [MACROS.index("sneak"), MACROS.index("noop")])
    sheltered = (v[:, COL["sealed"][0]] > 0) & (v[:, COL["sky"][0]] < .5)
    return late, late & wait, late & wait & sheltered


def composition(source, out):
    names = ["initial_demos"] + ["dagger_%02d" % i for i in range(3)]
    rows = []
    cum = np.zeros(len(MACROS), dtype=int)
    total, wait_total = 0, 0
    for name in names:
        with np.load(source / (name + ".npz")) as data:
            labels = data["labels"]
            counts = np.bincount(labels, minlength=len(MACROS))
            late, wait, sheltered = sealed_wait(data)
            n = len(labels)
            total += n
            wait_total += int(sheltered.sum())
            cum += counts
            print(name, "new/late/late_wait/late_sealed_wait", n, late.sum(), wait.sum(), sheltered.sum(),
                  "aggregate", total, wait_total, round(wait_total / total, 5), flush=True)
            rows.extend(dict(source=name, action=m, new_count=int(counts[i]), new_pct=100*counts[i]/n,
                             cumulative_count=int(cum[i]), cumulative_pct=100*cum[i]/total)
                        for i, m in enumerate(MACROS))
    with (out / "action_shares.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DayTrace:
    def __init__(self):
        self.actions = Counter()
        self.last = None
        self.moved = self.pairs = self.level_streak = self.max_level = 0
        self.first_dig = self.first_seal = None
        self.chops_on_log = 0
        self.longest_radius = 0.

    def __call__(self, env, agent):
        if env.sealed and self.first_seal is None:
            self.first_seal = env.ticks
        if agent.pending == "dig_down" and self.first_dig is None:
            self.first_dig = env.ticks
        if env.ticks >= 10800:
            return
        xy = (env.x, env.z)
        if self.last is None:
            self.spawn = xy
        else:
            self.pairs += 1
            self.moved += math.hypot(xy[0]-self.last[0], xy[1]-self.last[1]) > .01
        self.last = xy
        self.longest_radius = max(self.longest_radius, math.hypot(xy[0]-self.spawn[0], xy[1]-self.spawn[1]))
        self.actions[agent.pending] += 1
        self.level_streak = self.level_streak + 1 if agent.pending == "look_level" else 0
        self.max_level = max(self.max_level, self.level_streak)
        # Observer-only read of what the mock ray hits when a chop begins.
        if agent.pending == "chop":
            self.chops_on_log += (env._ray() or {}).get("type") == "log"

    def row(self):
        return dict(actions=dict(self.actions), moved=self.moved, pairs=self.pairs,
                    max_radius=self.longest_radius, max_level=self.max_level, chops_on_log=self.chops_on_log,
                    first_dig=self.first_dig, first_seal=self.first_seal)


def evaluate(path, temperatures, seeds):
    model, _ = load_checkpoint(str(path), "cpu")
    results = {}
    for temp in temperatures:
        rows = []
        for seed in seeds:
            trace = DayTrace()
            row = free_play(model, seed, temperature=temp, decision_observer=trace)
            if {"wooden_pickaxe", "wooden_sword"}.intersection(row["skills"]):
                row["skills"].append("tool")
            row["day_trace"] = trace.row()
            rows.append(row)
            if temp == 0 and "log" not in row["skills"]:
                n = sum(trace.actions.values())
                print("day-no-log", path.stem, seed, n,
                      [(m, k, round(k*100/n, 1)) for m, k in trace.actions.most_common(5)],
                      "moved", trace.moved, "/", trace.pairs, "radius", round(trace.longest_radius,1),
                      "max_level", trace.max_level, "on_target_chops", trace.chops_on_log, flush=True)
        print(path.stem, temp, "ticks", [r["ticks"] for r in rows], "days", sum(r["day"] for r in rows),
              "skills", [sum(k in r["skills"] for r in rows) for k in SKILLS], flush=True)
        results[temp] = rows
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    composition(args.source, args.out)
    for k in (2, 3):
        rows = evaluate(args.source / ("round_%d.pt" % k), (0., .3, .5, .7), TEST)
        (args.out / ("r%d.json" % k)).write_text(json.dumps(rows, indent=2))
