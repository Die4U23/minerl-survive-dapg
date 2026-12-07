"""Offline Route 1 acceptance. Run from the repo: python -m scripts.check_route1_mock."""
from collections import Counter, defaultdict
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.agents import DaytimeScript, PolicyAgent
from mc_rl.expert import Expert
from mc_rl.imitation import bc_step, train_bc
from mc_rl.macros import MACROS
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS

TASKS = ("nightfall", "survive_day")
FIT = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14)
SELECTION = (1, 21)  # train_bc's default held-out bucket is seed % 20 == 1
TEST = (60, 62, 63, 64, 65)


def check_daytime(seed):
    env = MockSurviveEnv(seed=seed, privileged=False)
    agent = DaytimeScript()
    raw = env.reset()
    transitions = {}
    done = False
    while not done:
        action = agent(raw, env)
        raw, _, done, info = env.step(action)
        for key in ("log", "planks", "stick", "crafting_table"):
            if raw["inventory"][key] > 0 and key not in transitions:
                transitions[key] = (info["survival_steps"], int(raw["inventory"][key]))
        if raw["inventory"]["crafting_table"] and action.get("sneak"):
            transitions.setdefault("sneak", (info["survival_steps"], 1))
    print("daytime", seed, transitions, "end_tick", info["survival_steps"])
    assert tuple(transitions) == ("log", "planks", "stick", "crafting_table", "sneak")
    ticks = [tick for tick, _ in transitions.values()]
    assert all(a < b for a, b in zip(ticks, ticks[1:]))
    assert {"turn_right", "chop"}.issubset(agent.macros)
    env.close()


def teacher_episode(task, seed, fit_rows=None, test_rows=None):
    teacher = Expert(seed=seed)
    env = TaskEnv(make_base_factory("mock"), expert=teacher)
    obs = env.reset(task, seed)
    actions = Counter()
    actual = Counter()
    switches = {}
    previous = None
    same = 0
    while True:
        before = env.state
        # Ask exactly once: several teacher skills maintain state on each decision.
        macro = teacher.act(before, env.priv, env.mem, env.tracker)
        index = MACROS.index(macro)
        assert obs["mask"][index], (task, seed, env.mem.ticks, macro)
        same = same + 1 if macro == previous else 0
        if test_rows is not None:
            test_rows.append((obs["vec"], obs["mask"], index))
        # Keep the start of each run and 1/16 of long repetitions for BC fitting.
        # Evaluation uses every decision of the external test worlds.
        if fit_rows is not None and (same < 4 or same % 16 == 0):
            fit_rows.append((obs["vec"], obs["pov"], obs["mask"], index, seed))
        actions[macro] += 1
        obs, _, done, info = env.step(index)
        after = env.state
        for item in ("log", "planks", "crafting_table", "wooden_pickaxe", "wooden_sword", "meat", "torch"):
            if after[item] > before[item]:
                actual[item] += 1  # count successful operations, not stack size
        if macro == "eat" and after["meat"] < before["meat"] and after["food"] > before["food"]:
            actual["meals"] += 1
        if macro == "seal_above" and after["sealed"] > before["sealed"] and not after["sky"]:
            actual["sealed"] += 1
        if macro == "place_torch" and after["torch"] < before["torch"]:
            actual["lit"] += 1
        if previous and macro != previous:
            if before["food"] < teacher.eat_below and before["meat"] and macro in ("equip_meat", "eat"):
                switches.setdefault("hunger", (int(before["ticks"]), previous, macro, before["food"]))
            if before["ticks"] >= teacher.shelter_tick and teacher.sheltering:
                switches.setdefault("shelter", (int(before["ticks"]), previous, macro, before["food"]))
        previous = macro
        if done:
            env.close()
            return actions, actual, switches, info["episode"]


def test_teacher():
    rows = []
    totals = {}
    print("teacher counts are successful operations verified by state deltas")
    for task in TASKS:
        counts = Counter()
        skills = Counter()
        seen_switches = set()
        for seed in TEST:
            act, success, switches, episode = teacher_episode(task, seed, test_rows=rows)
            counts.update(act)
            skills.update(success)
            seen_switches.update(switches)
            print("teacher", task, seed, "end", episode["survival_steps"], "score", episode["score"],
                  "effects", dict(success), "switches", switches)
        assert all(skills[k] > 0 for k in ("log", "planks", "crafting_table", "wooden_pickaxe",
                                            "meat", "meals", "torch", "lit", "sealed")), skills
        assert seen_switches == {"hunger", "shelter"}, seen_switches
        print("skill totals", task, dict(skills))
        totals[task] = counts
    print("action nightfall survive_day")
    for m in MACROS:
        print(m, *(totals[t][m] for t in TASKS))
    return rows


def tensors(rows):
    vec, mask, label = zip(*rows)
    return ({"vec": torch.from_numpy(np.stack(vec)), "mask": torch.from_numpy(np.stack(mask))},
            torch.tensor(label, dtype=torch.long))


def check_update(data):
    # Take a common and a rare class from real demonstrations.
    counts = np.bincount(data["labels"], minlength=len(MACROS))
    represented = np.flatnonzero(counts)
    classes = [counts.argmax(), represented[counts[represented].argmin()]]
    idx = [np.flatnonzero(data["labels"] == k)[0] for k in classes]
    obs = {k: torch.from_numpy(data[k][idx]) for k in ("vec", "mask")}
    labels = torch.from_numpy(data["labels"][idx])
    weights = torch.tensor(1 / np.sqrt(np.maximum(1, counts)), dtype=torch.float32)
    model = ActorCritic(obs["vec"].shape[1], len(MACROS), arch="mlp")
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    with torch.no_grad():
        expected = F.cross_entropy(model(obs)[0], labels, weight=weights).item()
        before = model.pi.weight.clone()
    loss = bc_step(model, opt, obs, labels, weights, max_grad_norm=.05)
    norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()
                                               if p.grad is not None])).item()
    assert np.isclose(loss, expected) and 0 < norm <= .050001
    assert all(not torch.equal(before[k], model.pi.weight[k]) for k in classes)
    one = bc_step(model, opt, {k: v[1:] for k, v in obs.items()}, labels[1:], weights)
    assert np.isfinite(one) and model.pi.weight.grad[classes[1]].norm() > 0
    print("bc_step weighted CE", loss, "expected", expected, "clipped_grad_norm", norm,
          "single_label", MACROS[classes[1]], "single_loss", one)


def equal_tree(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(left[k], right[k]) for k in left)
    return np.array_equal(left, right)


def student_episode(model, seed, reference=None):
    """Free rollout using standard observations only, at official action_repeat=1."""
    env = MockSurviveEnv(seed=seed, privileged=False, action_repeat=1)
    agent = PolicyAgent(model, device="cpu", deterministic=True)
    obs = env.reset()
    if reference is not None:
        peer = MockSurviveEnv(seed=seed, privileged=False, action_repeat=1)
        other = PolicyAgent(reference, device="cpu", deterministic=True)
        peer_obs = peer.reset()
    effects = Counter()
    done = False
    while not done:
        action = agent(obs, env)
        if reference is not None:
            assert equal_tree(obs, peer_obs)
            peer_action = other(peer_obs, peer)
            assert equal_tree(action, peer_action)
            peer_obs, _, peer_done, peer_info = peer.step(peer_action)
        next_obs, _, done, info = env.step(action)
        before, after = obs["inventory"], next_obs["inventory"]
        for item in ("log", "crafting_table", "wooden_pickaxe", "torch"):
            effects[item] += int(after[item] > before[item])
        effects["meal"] += int(bool(action.get("use")) and
                               next_obs["life_stats"]["food"] > obs["life_stats"]["food"])
        if reference is not None:
            assert peer_done == done and equal_tree(info, peer_info)
        obs = next_obs
    if reference is not None:
        assert equal_tree(obs, peer_obs)
        peer.close()
    env.close()
    print("autonomous student", seed, "end_tick", info["survival_steps"], "alive", info.get("alive"),
          "observed effects", dict(effects), "sealed", env.sealed,
          "checked every action and observation against pre-save model", reference is not None)


def train_and_check(test_rows):
    train_rows = []
    for seed in FIT + SELECTION:
        for task in TASKS:
            teacher_episode(task, seed, fit_rows=train_rows)
    data = {key: np.stack(col) for key, col in
            zip(("vec", "pov", "mask", "labels", "groups"), zip(*train_rows))}
    del train_rows
    split = data["groups"] % 20 != 1
    print("fit, model-selection, external-test decisions", split.sum(), (~split).sum(), len(test_rows))
    check_update(data)
    obs, targets = tensors(test_rows)
    torch.manual_seed(7)
    model = ActorCritic(obs["vec"].shape[1], len(MACROS), arch="mlp")
    with torch.no_grad():
        initial = F.cross_entropy(model(obs)[0], targets).item()
    model, hist = train_bc(data, model=model, arch="mlp", device="cpu", epochs=40, seed=7,
                           lr=.002, batch_size=128, balance=.8, log_fn=lambda _: None)
    print("training mean weighted loss by epoch", [round(e["loss"], 4) for e in hist])
    assert hist[-1]["loss"] < hist[0]["loss"]
    with torch.no_grad():
        path = Path(tempfile.mkdtemp(prefix="route1_mock_")) / "bc.pt"
        save_checkpoint(str(path), model)
        cpu, _ = load_checkpoint(str(path), device="cpu")
        expected = model.eval()(obs)
        logits, values = cpu.eval()(obs)
        assert torch.equal(expected[0], logits) and torch.equal(expected[1], values)
        assert torch.isfinite(logits).all() and torch.isfinite(values).all()
        prob = logits.softmax(-1)
        assert (~obs["mask"]).any() and torch.count_nonzero(prob[~obs["mask"]]) == 0
        pred = logits.argmax(-1)
        assert obs["mask"].gather(1, pred[:, None]).all()
        final = F.cross_entropy(logits, targets).item()
        acc = (pred == targets).float().mean().item()
        print("external-test unweighted CE before/after", initial, final, "accuracy", acc)
        assert final < initial and acc > targets.bincount().max().item() / len(targets)
        print("class correct support predicted recall")
        hits = {}
        for i, name in enumerate(MACROS):
            correct = int(((targets == i) & (pred == i)).sum())
            n = int((targets == i).sum())
            hits[name] = correct
            print(name, correct, n, int((pred == i).sum()), round(correct/n, 4) if n else "NA")
        agent = PolicyAgent(cpu, device="cpu", deterministic=True)
        env = MockSurviveEnv(seed=TEST[0], privileged=False)
        raw = env.reset()
        action = agent(raw, env)
        env.step(action)
        env.close()
        print("CPU checkpoint", path, "bytes", path.stat().st_size,
              "identical logits and values; illegal probability 0; executed macro", agent.macros[0])
        for name in ("craft_planks", "craft_table", "craft_pickaxe", "seal_above", "eat", "place_torch"):
            assert hits[name] > 0, f"no external-test true positives for {name}"
        for seed in TEST:
            student_episode(cpu, seed, reference=model if seed == TEST[0] else None)


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not (set(FIT + SELECTION) & set(TEST))
    assert not (set(FIT + SELECTION + TEST) & set(EVAL_SEEDS))
    for world in range(5):
        check_daytime(world)
    test_rows = test_teacher()
    train_and_check(test_rows)
    print("Route 1 mock checks passed.")
