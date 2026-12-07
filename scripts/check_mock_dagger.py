"""Three course DAgger rounds, archived checkpoints and deterministic free-play evidence."""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from mc_rl.agents import PolicyAgent
from mc_rl.features import MEAT_ITEMS
from mc_rl.imitation import run_dagger
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.render import render_dashboard
from mc_rl.task_env import TaskEnv, as_batch, make_base_factory
from mc_rl.tasks import get_task
from mc_rl.vec_env import SubprocVecEnv
from scripts.check_route1_mock import FIT, SELECTION, TASKS, TEST, teacher_episode
from survive_day.scoring import completed_day

ITEMS = ("log", "planks", "stick", "crafting_table", "wooden_pickaxe", "wooden_sword", "torch")
SKILLS = ITEMS + ("food", "meal", "sealed", "lit")


def prepare(directory):
    night = copy(get_task("nightfall"))
    night.horizon = 24000
    for name, task in [(t, t) for t in TASKS] + [("nightfall_extended_control", night)]:
        for seed in TEST:
            _, effects, _, ep = teacher_episode(task, seed)
            print("teacher", name, seed, ep["survival_steps"], dict(effects), flush=True)
            assert not ep["died"] and ep["survival_steps"] >= (16000 if name == "nightfall" else 24000)
            assert all(effects[k] > 0 for k in ("log", "crafting_table", "wooden_pickaxe", "wooden_sword",
                                                  "meat", "meals", "torch", "lit", "sealed"))
    rows = []
    for seed in FIT + SELECTION:
        for task in TASKS:
            teacher_episode(task, seed, fit_rows=rows)
    data = {k: np.stack(col) for k, col in zip(("vec", "pov", "mask", "labels", "groups"), zip(*rows))}
    np.savez_compressed(directory / "initial_demos.npz", **data)
    print("initial teacher decisions", len(rows))


def free_play(model, seed, temperature=0.0, inspect=None, decision_observer=None):
    env = MockSurviveEnv(seed=seed, privileged=False, action_repeat=1)
    agent = PolicyAgent(model, device="cpu", deterministic=temperature == 0, temperature=temperature or 1.)
    streak = longest = 0
    obs = env.reset()
    skills = set()
    while True:
        new_decision = not agent.queue
        action = agent(obs, env)
        if new_decision:
            if decision_observer is not None:
                decision_observer(env, agent)
            streak = streak + 1 if agent.pending == "look_level" else 0
            longest = max(longest, streak)
            if inspect is not None and streak == 50:
                inspect(model, obs, agent, seed)
        after, _, done, info = env.step(action)
        a, b = obs["inventory"], after["inventory"]
        skills.update(k for k in ITEMS if b[k] > a[k])
        meat_delta = sum(int(b.get(k, 0)) - int(a.get(k, 0)) for k in MEAT_ITEMS)
        if meat_delta > 0:
            skills.add("food")
        if meat_delta < 0 and action.get("use") and after["life_stats"]["food"] > obs["life_stats"]["food"]:
            skills.add("meal")
        if env.sealed:
            skills.add("sealed")
        if action.get("place") == "torch" and b["torch"] < a["torch"]:
            skills.add("lit")
        if done:
            break
        obs = after
    env.close()
    return dict(seed=seed, ticks=int(info["survival_steps"]), day=completed_day(info),
                skills=sorted(skills), macros=dict(Counter(agent.macros)), longest_level=longest)


class CountTrainingTicks(SubprocVecEnv):
    """The DAgger files omit partial episode ticks. Count them at the worker boundary."""
    ticks = 0

    def reset(self, *args):
        self.previous = [0] * self.num_envs
        return super().reset(*args)

    def poll(self, waiting):
        ready = super().poll(waiting)
        for i, (_, _, done, info, _) in ready:
            self.ticks += info["ticks"] - self.previous[i]
            self.previous[i] = 0 if done else info["ticks"]
        return ready


@torch.no_grad()
def development_score(model):
    env = TaskEnv(make_base_factory("mock", privileged=False))
    obs = env.reset("survive_day", SELECTION[0])
    while True:
        action, _, _ = model.act(to_tensors(as_batch([obs]), "cpu"), deterministic=True)
        obs, _, done, info = env.step(action.item())
        if done:
            env.close()
            return info["episode"]


def run(checkpoint, directory, steps):
    assert not set(TEST).intersection(FIT + SELECTION)
    model, _ = load_checkpoint(str(checkpoint), "cpu")
    history = {}
    def evaluate(tag, path):
        student, _ = load_checkpoint(str(path), "cpu")
        rows = [free_play(student, seed) for seed in TEST]
        history[tag] = rows
        print(tag, "ticks", [r["ticks"] for r in rows], "day", sum(r["day"] for r in rows),
              "skill episodes", {k: sum(k in r["skills"] for r in rows) for k in SKILLS}, flush=True)
        (directory / "autonomous.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        return student

    evaluate("BC", checkpoint)
    torch.manual_seed(7)
    vec = CountTrainingTicks(2, dict(kind="mock", privileged=True, expert=True, action_repeat=8))
    metrics = []
    def on_round(row):
        from mc_rl.features import VECTOR_NAMES
        tick_col, scale = next((i, s) for i, (name, s) in enumerate(VECTOR_NAMES) if name == "ticks")
        with np.load(directory / ("dagger_%02d.npz" % row["round"])) as demos:
            ticks = np.rint(demos["vec"][:, tick_col] * scale)
            late = int((ticks >= 10800).sum())
            print("new labels", len(ticks), "max tick", int(ticks.max()), ">=10800", late, flush=True)
            if steps >= 1800:
                assert late > 0
        archive = directory / ("round_%d.pt" % (row["round"] + 1))
        shutil.copyfile(directory / "bc.pt", archive)
        # PolicyAgent initializes the global torch seed; evaluation must not affect the next collection.
        with torch.random.fork_rng(devices=[]):
            student = evaluate(archive.stem, archive)
            ep = development_score(student.eval())
        metrics.append(dict(round=row["round"], ticks=vec.ticks, mean_score=ep["score"],
                            tasks={"survive_day": {"n": 1, "score": ep["score"], "success": float(ep["success"])}},
                            source="deterministic development rollout on seed %d" % SELECTION[0],
                            bc_acc=row["bc"]["val_acc"]))
        (directory / "metrics.jsonl").write_text(
            "".join(json.dumps(m) + "\n" for m in metrics), encoding="utf-8")
    try:
        run_dagger(vec, model, rounds=3, steps=steps, tasks=TASKS, seeds=FIT + SELECTION,
                   run_dir=str(directory), device="cpu", epochs=8, beta0=.5, beta_decay=.5,
                   demo_paths=[str(directory / "initial_demos.npz")], on_round_end=on_round)
    finally:
        vec.close()
    render_dashboard([str(directory)], str(directory / "dashboard.html"),
                     title="Mock DAgger · 开发种子自主得分 / DAgger 累计环境刻")
    assert len(metrics) == 3 and all(a["ticks"] < b["ticks"] for a, b in zip(metrics, metrics[1:]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("directory", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--steps", type=int, default=1800, help="decisions per worker per round")
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepare(args.directory)
    else:
        run(args.checkpoint, args.directory, args.steps)
