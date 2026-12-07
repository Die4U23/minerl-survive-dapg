"""Exercise the submitted entry point overlaid on a pristine v1.2.0 archive."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("agents", "expert", "imitation", "ppo")


def child(clean, work):
    sys.path.insert(0, str(clean))
    import numpy as np
    import torch
    import survive_day.eval as official
    from mc_rl.mock_env import MockSurviveEnv
    from survive_day.constants import EVAL_SEEDS

    torch.set_num_threads(1)
    rng = torch.get_rng_state().clone()
    with patch("socket.socket.connect", side_effect=AssertionError("network during import")), \
            patch.object(official, "make_env", side_effect=AssertionError("game during import")):
        from submission import agent, make_agent
    assert Path(sys.modules["submission"].__file__).resolve().parent == clean
    assert Path(sys.modules["mc_rl.agents"].__file__).resolve().parents[1] == clean
    assert Path(official.__file__).resolve().parents[1] == clean
    assert Path.cwd() != clean and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert not agent.model.training and all(v.device.type == "cpu" for v in agent.model.parameters())
    assert torch.equal(rng, torch.get_rng_state())

    def equal(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return np.array_equal(a, b)

    def internal(a):
        return (vars(a.mem), a.queue, a.pending, a.prev_state, a.macros, a._last_place,
                a.safety_actions, a.rng.bit_generator.state)

    fixtures = {s: [] for s in EVAL_SEEDS[:2]}
    trace = []
    current = None
    def factory(seed, action_repeat, **kwargs):
        nonlocal current
        current = seed
        return MockSurviveEnv(seed=seed, action_repeat=action_repeat, privileged=False)

    def observed(obs, view):
        first = view is not agent._env
        action = agent(obs, view)
        if first:
            fresh = make_agent()
            assert equal(action, fresh(obs, view)) and equal(internal(agent), internal(fresh))
        if current == EVAL_SEEDS[0]:
            trace.append(agent.pending)
        rows = fixtures[current]
        if len(rows) < 384:
            rows.append((obs, action))
        return action

    observed.pov_size = agent.pov_size
    with patch.object(official, "make_env", factory):
        report = official.evaluate(observed, seeds=EVAL_SEEDS[:2])
    for order in (tuple(fixtures), tuple(reversed(fixtures))):
        for s in order:
            env = MockSurviveEnv(seed=s, privileged=False, action_repeat=1)
            view = official.AgentEnvView(env)
            for obs, expected in fixtures[s]:
                assert equal(agent(obs, view), expected)
            env.close()
    assert torch.equal(rng, torch.get_rng_state())
    (work / "expected.json").write_text(json.dumps(dict(trace=trace, episode=report["episodes"][0])))
    print("clean import CPU, fresh state on both first actions, unchanged RNG; two full episodes",
          [(e["seed"], e["survival_steps"]) for e in report["episodes"]],
          "reordered action sequences", [len(v) for v in fixtures.values()])


def verify():
    import numpy as np
    with TemporaryDirectory(prefix="submission-check-") as td:
        work = Path(td).resolve()
        clean = work / "release"
        archive = work / "original.zip"
        subprocess.run(["git", "-C", str(ROOT), "archive", "--format=zip", "-o", str(archive), "v1.2.0"], check=True)
        with ZipFile(archive) as z:
            z.extractall(clean)
        for module in ALGORITHMS:
            rel = Path("mc_rl") / (module + ".py")
            shutil.copy2(ROOT / rel, clean / rel)
        shutil.copy2(ROOT / "submission.py", clean)
        (clean / "weights").mkdir()
        shutil.copy2(ROOT / "weights/best.pt", clean / "weights/best.pt")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child", str(clean), str(work)],
                       env=env, cwd=work, check=True)
        expected = json.loads((work / "expected.json").read_text())
        seed = expected["episode"]["seed"]
        replay = work / "cli"
        subprocess.run([sys.executable, str(ROOT / "scripts/mcrl.py"), "eval", "--agent", "submission",
                        "--env", "mock", "--action-repeat", "1", "--seeds", str(seed), "--workers", "1",
                        "--run", str(replay), "--record"], env=env, cwd=work, check=True)
        summary = json.loads((replay / "eval_submission.json").read_text(encoding="utf-8"))["episodes"][0]
        for key in ("seed", "survival_steps", "survived_day", "completed_day", "life", "food"):
            assert summary[key] == expected["episode"][key], key
        with np.load(next((replay / "replays").glob("*.npz"))) as data:
            trace = json.loads(str(data["meta"]))["trace"]
        assert len(trace) == (len(expected["trace"]) + 1) // 2
        for r in trace:
            tick = int(r["ticks"])
            assert tick == r["ticks"] and r["macro"] == expected["trace"][tick - 1]
        print("CLI replay matches clean official episode", seed, "recorded ticks/macros", len(trace),
              "final tick", trace[-1]["ticks"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--child", nargs=2, type=Path)
    args = p.parse_args()
    if args.child:
        child(*args.child)
    else:
        verify()
