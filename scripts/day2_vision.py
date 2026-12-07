"""Visual imitation ablation using the course CNN and a function-preserving MLP warm start."""
import argparse
import json
from pathlib import Path

import torch

from mc_rl.imitation import load_demos, train_bc
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint, to_tensors
from scripts.check_route1_mock import TEST
from scripts.day2_balance import balance_training
from scripts.day2_diagnosis import evaluate


@torch.no_grad()
def add_camera(model, batch):
    # ReLU(x)-ReLU(-x)=x. Initially the new trunk reproduces the vector policy
    # and value exactly up to floating point error; training can learn the RGB weights.
    config = model.config()
    config.update(arch="cnn", hidden=2*model.vec_hidden)
    net = ActorCritic(**config)
    net.vec.load_state_dict(model.vec.state_dict())
    linear = net.trunk[0]
    linear.weight.zero_()
    linear.bias.zero_()
    eye = torch.eye(model.vec_hidden)
    linear.weight[:, net.hidden:] = torch.cat([eye, -eye])
    for head, old in [(net.pi, model.pi), (net.v, model.v)]:
        head.weight.copy_(torch.cat([old.weight, -old.weight], dim=1))
        head.bias.copy_(old.bias)
    for a, b in zip(model(batch), net(batch)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    return net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7)
    paths = [args.source / "initial_demos.npz"] + sorted(args.source.glob("dagger_*.npz"))
    data = balance_training(load_demos([str(path) for path in paths]))
    vec, _ = load_checkpoint(str(args.source / "round_3.pt"), "cpu")
    batch = to_tensors({k: data[k][::300] for k in ("vec", "pov", "mask")}, "cpu")
    net = add_camera(vec, batch)
    net, _ = train_bc(data, model=net, epochs=8, lr=3e-4, seed=7, device="cpu")
    path = args.out / "visual.pt"
    save_checkpoint(str(path), net)
    torch.set_num_threads(1)
    results = evaluate(path, (0., .5), TEST)
    (args.out / "visual.json").write_text(json.dumps(results, indent=2))
