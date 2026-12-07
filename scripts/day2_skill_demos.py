"""Collect skill-transition context on new training worlds; evaluate a course CNN candidate."""
import argparse
from collections import Counter, deque
import json

import numpy as np
import torch
from pathlib import Path

from mc_rl.expert import Expert
from mc_rl.imitation import load_demos, train_bc
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.task_env import TaskEnv, make_base_factory
from scripts.check_route1_mock import TEST
from scripts.day2_balance import balance_training
from scripts.day2_diagnosis import evaluate
from scripts.day2_vision import add_camera
from survive_day.constants import EVAL_SEEDS

FRESH = tuple(range(1000, 1048))
CONFIRM = (71, 72, 73, 74, 75)


def collect(path):
    rows, effects = [], Counter()
    assert not set(FRESH).intersection((*TEST, *EVAL_SEEDS, *CONFIRM))
    for seed in FRESH:
        teacher = Expert(seed=seed)
        env = TaskEnv(make_base_factory("mock"), expert=teacher)
        obs = env.reset("survive_day", seed)
        window = deque(maxlen=16)
        kept = {}
        decision = 0
        while True:
            before = env.state
            label = env.expert_action()
            row = (obs["vec"], obs["pov"], obs["mask"], label, seed)
            window.append((decision, row))
            if decision < 128 or decision % 64 == 0:
                kept[decision] = row
            obs, _, done, _ = env.step(label)
            after = env.state
            changed = [k for k in ("log", "crafting_table", "wooden_pickaxe", "wooden_sword", "meat", "torch", "sealed")
                       if after[k] != before[k]]
            if changed:
                effects.update(changed)
                kept.update(window)
            decision += 1
            if done:
                break
        env.close()
        rows.extend(kept[i] for i in sorted(kept))
    data = {k: np.stack(v) for k, v in zip(("vec", "pov", "mask", "labels", "groups"), zip(*rows))}
    print("new worlds", FRESH[0], FRESH[-1], "sample rows", len(rows), "transition counts", effects, flush=True)
    np.savez_compressed(path, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    path = args.out / "skill_demos.npz"
    collect(path)
    paths = [args.source / "initial_demos.npz"] + sorted(args.source.glob("dagger_*.npz"))
    data = balance_training(load_demos([str(p) for p in paths]))
    with np.load(path) as new:
        data = {k: np.concatenate((v, new[k])) for k, v in data.items()}
    torch.manual_seed(7)
    vec, _ = load_checkpoint(str(args.source / "round_3.pt"), "cpu")
    example = to_tensors({k: data[k][::500] for k in ("vec", "pov", "mask")}, "cpu")
    model = add_camera(vec, example)
    model, _ = train_bc(data, model=model, device="cpu", epochs=8, lr=3e-4, seed=7)
    path = args.out / "skills_visual.pt"
    save_checkpoint(str(path), model)
    torch.set_num_threads(1)
    for tag, seeds in [("external", TEST), ("fresh", CONFIRM)]:
        rows = evaluate(path, (0., .5), seeds)
        (args.out / ("skills_" + tag + ".json")).write_text(json.dumps(rows, indent=2))
