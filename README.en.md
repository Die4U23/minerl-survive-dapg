# Minecraft Survival Agent

[简体中文](README.md) · English

Can an agent survive from dawn to the next morning while gathering wood, crafting tools, finding food and building shelter? This project compares behavior cloning (BC), DAgger and PPO with online expert supervision (DAPG) using MineRL 0.4.4 and the v1.2.0 course framework. A Minecraft day lasts 24,000 ticks. The course counts an episode as a full day if the agent finishes alive at or beyond tick 23,800.

## Official evaluation

**V7.5-Compliant survived 9 of the 10 fixed course seeds in the native `survive_day` evaluation.** In five of those episodes it also crafted and equipped both tools and sealed a shelter. Skill counts reflect inventory and world changes during evaluation. Separately recorded replays do not count toward these results.

| Policy | Full day | Median ticks survived | Logs collected | Crafting | Tools crafted | Shelter sealed |
|---|---:|---:|---:|---:|---:|---:|
| `random_macro` | 8/10 | 23,968.5 | 0/10 | 0/10 | 0/10 | 10/10 |
| `V7.5-Compliant` | **9/10** | **23,997.5** | 6/10 | 6/10 | 6/10 | 8/10 |

- The agent crafted a wooden pickaxe in 5/10 episodes and a wooden sword in 6/10. It sealed a shelter in 5/6 episodes with tools. On seeds `11 / 47 / 83 / 307 / 607`, it crafted and equipped each tool, sealed a shelter and survived the full day.
- Obtaining food, eating, and crafting and placing torches each scored 0/10. The only death occurred on seed `401` at tick 9,596. The server logged a Creeper explosion. The course classified it as `other`, with 300 air remaining.

## Policy and training budget

The five modules share a single **2,367,439-byte checkpoint (about 2.37 MB)**. `SpatialFCN` locates targets, `ReachHead` estimates whether a log is within reach, `SharedSkillHead` selects crafting and equipment actions, and `SwimBC` handles swimming. Once a handoff condition such as completing the tool chain or encountering danger is met, the frozen `Dual_v2.2` backbone takes over for the rest of the episode.

The student learns from scripted demonstrations through behavior cloning (BC). DAgger adds expert corrections on states the student visits. The PPO and DAPG comparison starts from the same checkpoint. DAPG also learns from expert labels on the current rollout.

- The submission's online RL run used **63,762 decision steps / 100 episodes**. The selected `ckpt_75` came from that run at 19,200 steps / 35 episodes, already included in the total.
- The other four modules used offline supervision and added **0 online RL episodes** each. Separate experiments included the `V7.5-DAPG` ablation with 127 cumulative episodes. That variant was excluded from the submission.

## Inference

[submission.py](submission.py) loads `weights/best.pt` relative to the module and runs in CPU-only `eval()` mode. Supply the checkpoint separately. The repository contains no weights. Inference uses only a standard 64×64 first-person image, a 67-dimensional state vector and per-episode memory. It has no privileged grid, entity list or ray observations. Each new evaluation environment triggers a full `reset()`, clearing queued actions and episode state and restarting the local RNG at seed `0`. The survival backbone uses reproducible probability sampling at temperature `T=0.5`.

## Quick start

Run this command from the repository root in a configured Python environment. The daytime script runs in the mock environment without a trained checkpoint or a Minecraft instance. The evaluation writes `runs/readme-daytime/eval_daytime.json`.

```bash
python scripts/mcrl.py eval --env mock --agent daytime --seeds 11 \
  --action-repeat 1 --workers 1 --run runs/readme-daytime
```

The tested Minecraft setup uses x86_64 Linux under WSL2, Python 3.8, JDK 8, Xvfb, NumPy 1.23.5 and CPU PyTorch 2.4.1. Running the game also requires the course-provided `minerl-0.4.4-cp38-cp38-linux_x86_64.whl`. The remaining Python dependencies are listed in [requirements.txt](requirements.txt).

## Code map

| Purpose | Entry point |
|---|---|
| Daytime baseline and expert gathering and shelter behavior | [agents.py](mc_rl/agents.py) · [expert.py](mc_rl/expert.py) |
| Demonstration collection, BC, DAgger, PPO and DAPG losses | [imitation.py](mc_rl/imitation.py) · [ppo.py](mc_rl/ppo.py) |
| Training, evaluation and replay commands | [mcrl.py](scripts/mcrl.py) |
| Ten-seed Minecraft evaluation with timeouts and resume support | [run_real_eval.py](scripts/run_real_eval.py) |
| Submission entry point | [submission.py](submission.py) · [Policy and episode reset](mc_rl/agents.py) |

The project builds on [SeasonMist/Homework2-MC v1.2.0](https://github.com/SeasonMist/Homework2-MC/tree/v1.2.0). The original copyright notice is preserved in the [MIT license](LICENSE).
