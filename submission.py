"""Course inference entry point for the checkpoint shipped in weights/best.pt."""
from pathlib import Path

import torch

from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint


def make_agent():
    path = Path(__file__).resolve().parent / "weights" / "best.pt"
    # ActorCritic initializes parameters before loading the saved state.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model, meta = load_checkpoint(str(path), device="cpu")
    mode = meta.get("decoder", {})
    temperature = mode.get("temperature", 0.5)
    return PolicyAgent(model.eval(), device="cpu", deterministic=temperature == 0,
                       temperature=temperature or 1.0, conf_threshold=mode.get("conf_threshold"),
                       dig_pulses=meta.get("dig_pulses", meta.get("cfg", {}).get("dig_pulses", 6)),
                       seed=0, pov_size=model.pov_size)


agent = make_agent()
