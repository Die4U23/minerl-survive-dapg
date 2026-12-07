# Minecraft 生存智能体

简体中文 · [English](README.en.md)

让智能体从清晨活到第二天，并在天黑前取得木材、合成工具、寻找食物和建造庇护所。项目基于 MineRL 0.4.4 和课程框架 v1.2.0，比较行为克隆（BC）、DAgger 和带在线老师监督的 PPO（DAPG）。一个昼夜为 24,000 个游戏刻，课程将终局仍存活且达到 23,800 刻的回合计为全天。

## 目前的真机结果

脚本老师在两个开发种子上都活满了一天。两局均取得原木、制作工作台和木镐，但都没有取得食物、实际进食或制作并放置火把。下表记录真实 Minecraft 中的库存与环境变化。学习策略的正式十种子评测仍待完成。

| 开发种子 | 存活刻数 | 采木 | 工作台 | 木镐 | 取得食物 | 实际进食 | 封顶庇护 | 制作并放置火把 |
|---|---:|---|---|---|---|---|---|---|
| 71 | 23,995 | ✓ | ✓ | ✓ | — | — | — | — |
| 72 | 23,998 | ✓ | ✓ | ✓ | — | — | ✓ | — |

种子 71 说明了单看存活时长会漏掉什么。老师挖井后，第 11,056 刻因低于出生高度而触发返回出生点的逻辑。当时空气为 300，背包里有 11 块泥土。从第 11,160 刻起，它在井中连续前跳 1,605 次，水平位置始终不变。种子 72 则成功封顶，但直到第 7,784 刻才进入狩猎，在第 9,000 刻截止前没有发现猎物。

## 学习方法

1. **BC** 用老师示范训练策略。老师可读取附近方块、实体和准星信息，学生 CNN 的输入是标准 POV 图像与状态向量，输出为合法宏动作。
2. **DAgger（A 组）** 让学生参与采集，由老师为走到的状态重新标注。长视距采集覆盖白天技能和约第 10,800 刻的庇护切换点。
3. **PPO / DAPG（B、C 组）** 从同一份 DAgger 权重出发，先做三次 Critic 预热。B 使用 PPO；C 额外学习当前 PPO 轨迹上的在线老师标签。

**模拟环境（mock-only）**：在种子 71–75 的一次 CNN 短训对照中，纯 BC 的采木和工作台均为 0/5；三轮 DAgger 后，两项均为 5/5，工具为 2/5，实际进食为 1/5。两种策略的全天存活均为 0/5。

## 快速运行

在仓库根目录、已配置的 Python 环境中执行。以下命令可直接测试白天脚本，无需训练权重或启动 Minecraft。评测结果写入 `runs/readme-daytime/eval_daytime.json`。

```bash
python -m pytest -q
python scripts/mcrl.py eval --env mock --agent daytime --seeds 11 \
  --action-repeat 1 --workers 1 --run runs/readme-daytime
```

已验证的真机环境为 x86_64 Linux / WSL2、Python 3.8、JDK 8、Xvfb、NumPy 1.23.5 和 PyTorch 2.4.1 CPU 版。真机运行还需要从课程渠道获取 `minerl-0.4.4-cp38-cp38-linux_x86_64.whl`。安装步骤见[课程环境说明](Homework2-Minecraft.md)，Python 依赖见[requirements.txt](requirements.txt)。

## 代码入口

| 用途 | 入口 |
|---|---|
| 白天基线、老师的采集与庇护逻辑 | [agents.py](mc_rl/agents.py) · [expert.py](mc_rl/expert.py) |
| 示范采集、BC、DAgger、PPO 与 DAPG 损失 | [imitation.py](mc_rl/imitation.py) · [ppo.py](mc_rl/ppo.py) |
| 训练、评测和回放命令 | [mcrl.py](scripts/mcrl.py) |
| 十种子真机调度、超时记录与断点续跑 | [run_real_eval.py](scripts/run_real_eval.py) |
| 提交入口 | [submission.py](submission.py) 从同级目录的 `weights/best.pt` 加载兼容权重，在 CPU 上确定性推理。权重需另行提供。 |

课程框架来自 [SeasonMist/Homework2-MC v1.2.0](https://github.com/SeasonMist/Homework2-MC/tree/v1.2.0)，原始版权声明保留于 [MIT 许可证](LICENSE)。
