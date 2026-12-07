"""Measure one reset/step/close cycle including descendant RSS on Linux."""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def probe(kind, steps):
    from mc_rl.task_env import make_base_factory
    parent = psutil.Process()
    peak = 0
    java = {}
    stop = threading.Event()

    def sample():
        nonlocal peak
        rss = 0
        for p in [parent] + parent.children(recursive=True):
            try:
                rss += p.memory_info().rss
                if p.name() == "java":
                    java[(p.pid, p.create_time())] = p
            except psutil.NoSuchProcess:
                continue
        peak = max(peak, rss)

    def monitor():
        while not stop.wait(.05):
            sample()

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        env = make_base_factory(kind, privileged=False, action_repeat=1)(0)
        try:
            env.reset()
            reset = time.perf_counter() - start
            begin = time.perf_counter()
            for i in range(1, steps + 1):
                _, _, done, _ = env.step(env.action_space.no_op())
                if done:
                    break
            elapsed = time.perf_counter() - begin
            sample()
        finally:
            env.close()
        time.sleep(2)
    finally:
        stop.set()
        thread.join()
    remaining = {}
    for (pid, _), proc in java.items():
        try:
            if proc.is_running():
                remaining[pid] = proc.status()
        except psutil.NoSuchProcess:
            pass
    print(json.dumps(dict(mode=kind, reset_seconds=reset, steps=i, steps_per_second=i/elapsed,
                          peak_tree_rss_mib=peak/2**20, java_seen=len(java), java_remaining=remaining)))
    if remaining:
        raise SystemExit("Java descendants remain after close")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["mock", "minerl"], required=True)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    probe(args.env, args.steps)
