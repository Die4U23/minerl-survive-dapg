"""Matched post-DAgger fine-tuning on real teacher labels from the saved mock rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mc_rl.imitation import load_demos, train_bc
from mc_rl.models import load_checkpoint, save_checkpoint
from scripts.check_route1_mock import TEST
from scripts.day2_diagnosis import evaluate, sealed_wait


def balance_training(data):
    rng = np.random.default_rng(7)
    groups = data["groups"]
    train = groups % 20 != 1
    late, _, wait = sealed_wait(data)
    labels = data["labels"]
    assert not set(groups).intersection(TEST)
    indices = np.arange(len(labels))
    for seed in np.unique(groups[train]):
        waiting = np.flatnonzero((groups == seed) & wait)
        day = np.flatnonzero((groups == seed) & ~late)
        if len(day) and len(waiting):
            drop = rng.choice(waiting, size=4*len(waiting)//5, replace=False)
            weights = np.bincount(labels[day])[labels[day]].astype(float) ** -.5
            indices[drop] = rng.choice(day, len(drop), p=weights/weights.sum())
    assert np.array_equal(groups[indices], groups)
    assert np.array_equal(indices[~train], np.flatnonzero(~train))
    print("train/validation rows", train.sum(), (~train).sum(), "late sealed waits before/after",
          wait[train].sum(), wait[indices[train]].sum(), flush=True)
    return {key: array[indices] for key, array in data.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    paths = [args.source / "initial_demos.npz"] + sorted(args.source.glob("dagger_*.npz"))
    data = load_demos([str(path) for path in paths])
    for name in ("control", "balanced"):
        model, _ = load_checkpoint(str(args.source / "round_3.pt"), "cpu")
        samples = balance_training(data) if name == "balanced" else data
        model, history = train_bc(samples, model=model, epochs=8, lr=3e-4, seed=7, device="cpu")
        path = args.out / (name + ".pt")
        save_checkpoint(str(path), model)
        rows = evaluate(path, (0., .5), TEST)
        (args.out / (name + ".json")).write_text(json.dumps(rows, indent=2))
