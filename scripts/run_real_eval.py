"""One owned subprocess per official seed; store official reports plus observed skill events."""
import argparse
import csv
import filecmp
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from survive_day.constants import EVAL_SEEDS
from survive_day.scoring import check_seeds, summarize

GROUPS = ("noop", "random_macro", "daytime", "A_dagger", "B_ppo", "C_dapg", "A_v2", "C_v2")
SKILLS = ("log", "craft", "shelter", "tool", "food", "meal", "torch", "torch_placed")


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


class ObservedEnv:
    def __init__(self, env, events, record=None):
        self.base = env
        self.action_space = env.action_space
        self.action_repeat = env.action_repeat
        self.events = events
        self.record = record
        self.damage = []
        self.dig = None
        self.last_place = None
        self.last_use = -100
        self.tick = 0

    def reset(self):
        from mc_rl.features import snapshot
        obs = self.base.reset()
        self.state = snapshot(obs)
        return obs

    def close(self):
        self.base.close()

    def step(self, action):
        from mc_rl.features import snapshot
        before = self.state
        obs, reward, done, info = self.base.step(action)
        now = snapshot(obs)
        tick = int(info["survival_steps"])
        if now["life"] < before["life"]:
            self.damage.append(dict(tick=tick, before=before["life"], after=now["life"]))
        def hit(key, condition):
            if condition:
                self.events.setdefault(key, tick)
        hit("log", now["log"] > before["log"])
        hit("craft", any(now[k] > before[k] for k in ("planks", "stick", "crafting_table")))
        hit("tool", any(now[k] > before[k] for k in ("wooden_pickaxe", "wooden_sword")))
        hit("food", now["meat"] > before["meat"])
        if action.get("use"):
            self.last_use = tick
        hit("meal", tick - self.last_use <= 4 and now["meat"] < before["meat"] and now["food"] > before["food"])
        hit("torch", now["torch"] > before["torch"])
        if action.get("attack") and before["pitch"] > 45 and self.dig is None:
            self.dig = (before["x"], before["y"], before["z"])
        if self.dig and (now["x"] - self.dig[0])**2 + (now["z"] - self.dig[2])**2 > 1.2**2:
            self.dig = None
        item = action.get("place")
        if item in ("dirt", "cobblestone", "torch"):
            self.last_place = (str(item), tick, before[str(item)], False)
        if self.last_place:
            item, started, count, consumed = self.last_place
            consumed = consumed or now[item] < count
            if tick - started <= 8 and consumed:
                hit("torch_placed", item == "torch")
                hit("shelter", item in ("dirt", "cobblestone") and self.dig is not None
                    and self.dig[1] - now["y"] >= 2 and now["sky"] < .5)
            self.last_place = (item, started, count, consumed) if tick - started < 8 else None
        self.state = now
        if self.record:
            self.record(obs, now, tick, done, [k for k, t in self.events.items() if t == tick])
        return obs, reward, done, info


def worker(args, folder, seed):
    started = time.monotonic()
    import torch
    import survive_day.eval as official
    from mc_rl.agents import DaytimeScript, PolicyAgent, RandomMacroAgent
    from mc_rl.mock_env import MockSurviveEnv
    from mc_rl.models import load_checkpoint

    torch.set_num_threads(1)
    if args.group in GROUPS[3:]:
        model, meta = load_checkpoint(str(folder / "checkpoint.pt"), device="cpu")
        agent = PolicyAgent(model, deterministic=args.temperature == 0, temperature=args.temperature or 1,
                            seed=0, pov_size=model.pov_size, dig_pulses=meta.get("dig_pulses", meta.get("cfg", {}).get("dig_pulses", 6)),
                            conf_threshold=args.conf_threshold)
    elif args.group == "noop":
        def agent(obs, view):
            return view.action_space.no_op()
    else:
        agent = RandomMacroAgent(seed=seed) if args.group == "random_macro" else DaytimeScript()
    events = {}
    observed = None
    frames, trace = [], []
    def record(obs, state, tick, done, newly):
        from mc_rl.features import pov_array
        if tick % 32 and not done and not newly:
            return
        frames.append(pov_array(obs, 64).copy())
        row = {k: state[k] for k in ("life", "food", "sun", "dy", "log", "planks", "stick",
                                    "crafting_table", "dirt", "meat", "hand", "pitch")}
        trace.append(dict(row, ticks=tick, macro=getattr(agent, "pending", "noop"),
                          newly=newly, reward=0, score=0))
    real_factory = official.make_env
    def factory(world_seed, **kwargs):
        nonlocal observed
        if args.env == "mock":
            base = MockSurviveEnv(seed=world_seed, action_repeat=kwargs["action_repeat"], privileged=False)
        else:
            base = real_factory(world_seed, **kwargs)
        observed = ObservedEnv(base, events, record if args.record else None)
        return observed
    # Only the worker's env factory is instrumented. Official scoring and report writers run unchanged.
    official.make_env = factory
    try:
        report = official.evaluate(agent, seeds=[seed], action_repeat=1)
    finally:
        official.make_env = real_factory
    official.write_report(report, str(folder / ("%d.official.json" % seed)))
    if args.record:
        import numpy as np
        from mc_rl.render import save_replay
        ep = report["episodes"][0]
        episode = dict(task="survive_day", survival_steps=ep["survival_steps"],
                       success=ep["completed_day"], died=not ep["alive"])
        save_replay(str(folder), "seed%d" % seed, dict(frames=np.stack(frames), trace=trace,
                                                       episode=episode, seed=seed))
    save(folder / ("%d.json" % seed), dict(status="completed", seed=seed, skills=events,
         damage=observed.damage, seconds=round(time.monotonic() - started, 3)))


def supervise(args, folder, seed):
    path = folder / ("%d.json" % seed)
    replay_ok = not args.record or (folder / "replays" / ("seed%d.npz" % seed)).is_file()
    if replay_ok and path.exists() and json.loads(path.read_text())["status"] == "completed":
        print(seed, "resume: cached completed", flush=True)
        return
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(seed),
               "--out", str(args.out), "--env", args.env, "--group", args.group,
               "--temperature", str(args.temperature)]
    if args.conf_threshold is not None:
        command.extend(["--conf-threshold", str(args.conf_threshold)])
    if args.record:
        command.append("--record")
    started = time.monotonic()
    known = {}
    with (folder / ("%d.log" % seed)).open("a", encoding="utf8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=os.name == "posix", cwd=folder)
        owned = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                try:
                    for child in owned.children(recursive=True):
                        known[(child.pid, child.create_time())] = child
                except psutil.NoSuchProcess:
                    pass
                if time.monotonic() - started >= args.timeout:
                    raise subprocess.TimeoutExpired(command, args.timeout)
                time.sleep(.1)
            status = "completed" if proc.returncode == 0 else "process_error"
        except subprocess.TimeoutExpired:
            status = "timeout"
        finally:
            if proc.poll() is None:
                # Fresh session created for this seed; the live owner pins its process group ID.
                try:
                    if os.name == "posix" and os.getpgid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except ProcessLookupError:
                    pass  # Finished between poll and signalling.
            for child in known.values():
                try:
                    if child.is_running():
                        child.kill()
                except psutil.NoSuchProcess:
                    pass
            proc.wait()
    if status != "completed":
        save(path, dict(seed=seed, status=status, exitcode=proc.returncode,
                        seconds=round(time.monotonic() - started, 3)))
    print(seed, status, flush=True)


def run(args, folder):
    from survive_day.eval import write_report
    folder.mkdir(parents=True, exist_ok=True)
    if args.group in GROUPS[3:]:
        if args.checkpoint is None:
            raise ValueError("provide --checkpoint for the selected learned group")
        frozen = folder / "checkpoint.pt"
        if frozen.exists() and not filecmp.cmp(str(args.checkpoint), str(frozen), shallow=False):
            raise ValueError("checkpoint differs from this run; use a separate output directory")
        if not frozen.exists():
            import shutil
            shutil.copyfile(args.checkpoint, frozen)
        mode_file = folder / "inference.json"
        mode = dict(temperature=args.temperature, seed=0, deterministic=args.temperature == 0)
        if args.conf_threshold is not None:
            mode["conf_threshold"] = args.conf_threshold
        if mode_file.exists() and json.loads(mode_file.read_text()) != mode:
            raise ValueError("Inference mode differs; use a separate output directory")
        if not mode_file.exists() and args.temperature and any(folder.glob("*.official.json")):
            raise ValueError("Existing official results used greedy inference; use a separate output directory")
        save(mode_file, mode)
    seeds = tuple(map(int, args.seeds.split(","))) if args.seeds else EVAL_SEEDS
    check_seeds(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or args.workers < 1 or args.timeout <= 0:
        raise ValueError("need distinct official seeds, positive worker count and timeout")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda s: supervise(args, folder, s), seeds))
    rows, eps, resolutions = [], [], []
    for seed in EVAL_SEEDS:
        path = folder / ("%d.json" % seed)
        if not path.exists():
            continue
        entry = json.loads(path.read_text())
        row = dict(seed=seed, status=entry["status"])
        if entry["status"] == "completed":
            raw = json.loads((folder / ("%d.official.json" % seed)).read_text())
            ep = raw["episodes"][0]
            eps.append(ep)
            resolutions.append(raw["pov_size"])
            row.update(ticks=ep["survival_steps"], alive=ep["alive"], day=ep["completed_day"])
            row.update({k: int(k in entry["skills"]) for k in SKILLS})
        rows.append(row)
    with (folder / "skills.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "status", "ticks", "alive", "day"] + list(SKILLS))
        writer.writeheader()
        writer.writerows(rows)
    if len(eps) == len(EVAL_SEEDS):
        report = summarize(eps)
        report["pov_size"] = resolutions[0]
        name = args.group if args.group in GROUPS[:3] else "policy"
        write_report(report, str(folder / (name + ".json")))
    if any(r["status"] != "completed" for r in rows if r["seed"] in seeds):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True, choices=GROUPS)
    p.add_argument("--env", required=True, choices=["mock", "minerl"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--temperature", type=float, default=0, help="0 uses greedy inference")
    p.add_argument("--conf-threshold", type=float, help="greedy above this untempered legal-action probability")
    p.add_argument("--record", action="store_true", help="save a replay from each evaluated trajectory")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=float, default=2400, help="wall seconds per seed including launch")
    p.add_argument("--seeds", help="comma-separated subset for a retry; default all ten official seeds")
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.out = args.out.resolve()
    folder = args.out / args.env / args.group
    if args.worker is not None:
        worker(args, folder, args.worker)
    else:
        run(args, folder)
