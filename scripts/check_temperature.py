"""Inspect a real greedy lock and compare temperatures on the frozen BC policy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mc_rl.features import vectorize
from mc_rl.macros import MACROS, action_mask
from mc_rl.models import load_checkpoint
from scripts.check_mock_dagger import SKILLS, free_play
from scripts.check_route1_mock import TEST


def main(checkpoint, out):
    model, _ = load_checkpoint(str(checkpoint), "cpu")
    found = {}
    def inspect(model, obs, agent, seed):
        if seed in found:
            return
        state = agent.prev_state
        vec = vectorize(state, agent.task_index)
        mask = action_mask(state)
        with torch.no_grad():
            logits = model({"vec": torch.from_numpy(vec[None]), "mask": torch.from_numpy(mask[None]),
                            "pov": torch.as_tensor(obs["pov"][None])})[0][0]
            probs = logits.softmax(-1)
        top = logits.argsort(descending=True)[:5].tolist()
        found[seed] = dict(tick=int(state["ticks"]), pitch=state["pitch"], mask=mask.tolist(),
                           legal=[m for m, ok in zip(MACROS, mask) if ok],
                           top=[(MACROS[i], logits[i].item(), probs[i].item()) for i in top])
        print("lock", seed, json.dumps(found[seed]), flush=True)

    history = {}
    rng = torch.get_rng_state().clone()
    np_state = np.random.get_state()
    for t in (0., .3, .5, .7):
        rows = [free_play(model, s, temperature=t, inspect=inspect if t == 0 else None) for s in TEST]
        history[t] = rows
        print("T", t, "ticks", [r["ticks"] for r in rows], "days", sum(r["day"] for r in rows),
              "longest_level", [r["longest_level"] for r in rows],
              "skills", {k:sum(k in r["skills"] for r in rows) for k in SKILLS}, flush=True)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(np.array_equal(a,b) for a,b in zip(np_state, np.random.get_state()))
    assert found
    out.write_text(json.dumps(dict(locks=found, runs=history), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    main(args.checkpoint, args.out)
