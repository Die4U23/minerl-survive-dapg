"""Course inference entry point for the checkpoint shipped in weights/best.pt."""
from pathlib import Path

import torch

from mc_rl.agents import PolicyAgent, UnifiedV75Agent, UnifiedV75Policy, load_checkpoint


def make_agent():
    path = Path(__file__).resolve().parent / "weights" / "best.pt"
    # ActorCritic initializes parameters before loading the saved state.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model, meta = load_checkpoint(str(path), device="cpu")
    if isinstance(model, UnifiedV75Policy):
        return UnifiedV75Agent(model)
    return PolicyAgent(model.eval(), device="cpu", deterministic=False, temperature=0.5,
                       dig_pulses=1, seed=0, pov_size=model.pov_size)


agent = make_agent()
