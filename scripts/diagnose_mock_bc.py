"""Replay the Route 1 external teacher worlds and diagnose the frozen MLP."""
import argparse
import importlib.util
from collections import Counter, defaultdict
from copy import deepcopy
import sys

import numpy as np
import torch

from mc_rl.expert import Expert, wrap
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint
from mc_rl.task_env import TaskEnv, make_base_factory
from scripts.check_route1_mock import TASKS, TEST, tensors

TARGETS = ("turn_left", "turn_right", "equip_meat")


class TurnTrace:
    def _turn_towards(self, state, yaw_target):
        action = super()._turn_towards(state, yaw_target)
        if action:
            self.turn = (sys._getframe(1).f_code.co_name, round(wrap(yaw_target - state["yaw"]), 2))
        return action


def main(path, teacher_class):
    class TracedExpert(TurnTrace, teacher_class):
        pass
    rows, context, latch_changes = [], [], Counter()
    for task in TASKS:
        for seed in TEST:
            teacher = TracedExpert(seed=seed)
            env = TaskEnv(make_base_factory("mock"), expert=teacher)
            obs = env.reset(task, seed)
            while True:
                state = env.state
                teacher.turn = None
                eating, shelter = getattr(teacher, "eating", False), teacher.sheltering
                # Replay latch-only counterfactuals from the same pre-decision state.
                alt = deepcopy(teacher) if (eating or shelter) and state["meat"] and state["food"] < 19 else None
                wander_alt = deepcopy(teacher) if teacher.wander_steps % 30 == 29 else None
                macro = teacher.act(state, env.priv, env.mem, env.tracker)
                if alt is not None and macro in TARGETS:
                    alt.eating = alt.sheltering = False
                    choice = alt.act(state, env.priv, env.mem, env.tracker)
                    latch_changes[macro] += int(choice != macro)
                if macro in TARGETS[:2] and wander_alt is not None and not teacher.turn:
                    # Same input and counters, independently seeded RNGs on this real decision.
                    choices = set()
                    for seed_override in (0, 2):
                        clone = deepcopy(wander_alt)
                        clone.rng = np.random.default_rng(seed_override)
                        choices.add(clone.act(state, env.priv, env.mem, env.tracker))
                    latch_changes[("rng", macro)] += int(len(choices) > 1)
                idx = MACROS.index(macro)
                rows.append((obs["vec"], obs["mask"], idx))
                context.append((task, seed, state["ticks"], teacher.turn, eating, shelter,
                                state["food"], state["hand"]))
                obs, _, done, _ = env.step(idx)
                if done:
                    break
            env.close()
    obs, labels = tensors(rows)
    model, _ = load_checkpoint(path, "cpu")
    with torch.no_grad():
        pred = model.eval()(obs)[0].argmax(-1).numpy()
    labels = labels.numpy()
    vec, masks = obs["vec"].numpy(), obs["mask"].numpy()
    groups = defaultdict(list)
    for i, mask in enumerate(masks):
        groups[(context[i][0], mask.tobytes())].append(i)
    print("external", len(rows), "accuracy", float((pred == labels).mean()))
    for name in TARGETS:
        ii = np.flatnonzero(labels == MACROS.index(name))
        print(name, "predictions", dict(Counter(MACROS[p] for p in pred[ii])),
              "sources", dict(Counter((context[i][3] or ("wander_or_eat",))[0] for i in ii)),
              "changed_by_clearing_both_latches", latch_changes[name],
              "same_input_rng_flip", latch_changes[("rng", name)])
        pairs = []
        for i in ii[pred[ii] != labels[ii]]:
            others = np.array([j for j in groups[(context[i][0], masks[i].tobytes())]
                               if context[j][1] != context[i][1] and labels[j] != labels[i]])
            if len(others):
                distances = np.max(np.abs(vec[others] - vec[i]), axis=1)
                k = distances.argmin()
                pairs.append((float(distances[k]), i, others[k]))
        print("misclassified cross-seed conflicts (same task/mask): exact",
              sum(d == 0 for d, _, _ in pairs), "max_abs<=0.02",
              sum(d <= .02 for d, _, _ in pairs), "errors", int((pred[ii] != labels[ii]).sum()))
        if pairs:
            d, i, j = min(pairs)
            print("closest", d, context[i], MACROS[labels[i]], context[j], MACROS[labels[j]])
        if name == "equip_meat":
            print("food,hand", dict(Counter((context[i][6], context[i][7]) for i in ii)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--teacher-source", help="Archived pre-change teacher source for baseline diagnosis")
    torch.set_num_threads(1)
    args = parser.parse_args()
    cls = Expert
    if args.teacher_source:
        spec = importlib.util.spec_from_file_location("diagnosis_teacher", args.teacher_source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls = module.Expert
    main(args.checkpoint, cls)
