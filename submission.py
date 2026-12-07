"""Course CPU inference entry point. best.pt currently holds a mock checkpoint."""
from pathlib import Path

import torch

from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint


def make_agent():
    path = Path(__file__).resolve().parent / "weights" / "best.pt"
    # ActorCritic initializes parameters before loading the saved state.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model, _ = load_checkpoint(str(path), device="cpu")
    return PolicyAgent(model.eval(), device="cpu", deterministic=True, seed=0,
                       pov_size=model.pov_size)


agent = make_agent()
