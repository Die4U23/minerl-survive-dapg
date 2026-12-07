# Minecraft Survival Agent

[简体中文](README.md) · English

Can an agent survive from dawn to the next morning while gathering wood, crafting tools, finding food and building shelter? This project compares behavior cloning (BC), DAgger and PPO with online expert supervision (DAPG) using MineRL 0.4.4 and the v1.2.0 course framework. A Minecraft day lasts 24,000 ticks. The course counts an episode as a full day if the agent finishes alive at or beyond tick 23,800.

## Results in Minecraft

The scripted expert survived a full day on both development seeds. In both worlds it collected logs and crafted a table and a wooden pickaxe. Neither run yielded food, a meal or a crafted and placed torch. The table reports observed changes in inventory and world state. The official ten-seed evaluation of the learned policy is pending.

| Development seed | Ticks survived | Logs | Crafting table | Wooden pickaxe | Food obtained | Food eaten | Shelter sealed | Torch crafted and placed |
|---|---:|---|---|---|---|---|---|---|
| 71 | 23,995 | ✓ | ✓ | ✓ | — | — | — | — |
| 72 | 23,998 | ✓ | ✓ | ✓ | — | — | ✓ | — |

Seed 71 illustrates what survival time alone can miss. After digging a shaft, the expert triggered its return-to-spawn rule at tick 11,056 because it had descended below its spawn height. It still had 300 air and 11 dirt blocks. From tick 11,160 onward it jumped forward 1,605 times without moving horizontally. On seed 72 it sealed the shelter, but only started hunting at tick 7,784 and detected no prey before the tick 9,000 cutoff.

## Learning methods

1. **BC** trains the policy on expert demonstrations. The expert can observe nearby blocks, entities and the crosshair target. The student CNN uses the standard first-person image and state vector to select a legal macro action.
2. **DAgger (A)** lets the student act during collection and asks the expert to label the states reached. Long rollouts cover daytime skills and the shift to shelter around tick 10,800.
3. **PPO / DAPG (B and C)** start from the same DAgger checkpoint and run three critic warm-up updates. B uses PPO. C adds a supervised loss on expert labels collected along the current PPO trajectory.

**Mock-only experiment.** In a short CNN run on seeds 71–75, BC collected logs and crafted a table in 0/5 episodes. After three DAgger rounds, the student did both in 5/5 episodes, crafted a tool in 2/5 and ate food in 1/5. Both policies survived a full day in 0/5 episodes.

## Quick start

Run these commands from the repository root in a configured Python environment. The daytime script runs in the mock environment without a trained checkpoint or a Minecraft instance. The evaluation writes `runs/readme-daytime/eval_daytime.json`.

```bash
python -m pytest -q
python scripts/mcrl.py eval --env mock --agent daytime --seeds 11 \
  --action-repeat 1 --workers 1 --run runs/readme-daytime
```

The tested Minecraft setup uses x86_64 Linux under WSL2, Python 3.8, JDK 8, Xvfb, NumPy 1.23.5 and CPU PyTorch 2.4.1. Running the game also requires the course-provided `minerl-0.4.4-cp38-cp38-linux_x86_64.whl`. See the [course setup instructions (Chinese)](Homework2-Minecraft.md) and [Python requirements](requirements.txt).

## Code map

| Purpose | Entry point |
|---|---|
| Daytime baseline and expert gathering and shelter behavior | [agents.py](mc_rl/agents.py) · [expert.py](mc_rl/expert.py) |
| Demonstration collection, BC, DAgger, PPO and DAPG losses | [imitation.py](mc_rl/imitation.py) · [ppo.py](mc_rl/ppo.py) |
| Training, evaluation and replay commands | [mcrl.py](scripts/mcrl.py) |
| Ten-seed Minecraft evaluation with timeouts and resume support | [run_real_eval.py](scripts/run_real_eval.py) |
| Submission entry point | [submission.py](submission.py) loads a compatible checkpoint from `weights/best.pt` relative to the module and performs deterministic CPU inference. Supply the weights separately. |

The project builds on [SeasonMist/Homework2-MC v1.2.0](https://github.com/SeasonMist/Homework2-MC/tree/v1.2.0). The original copyright notice is preserved in the [MIT license](LICENSE).
