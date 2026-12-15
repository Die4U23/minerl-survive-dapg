# Minecraft 生存智能体

简体中文 · [English](README.en.md)

让智能体从清晨活到第二天，并在天黑前取得木材、合成工具、寻找食物和建造庇护所。项目基于 MineRL 0.4.4 和课程框架 v1.2.0，比较行为克隆（BC）、DAgger 和带在线老师监督的 PPO（DAPG）。一个昼夜为 24,000 个游戏刻，课程将终局仍存活且达到 23,800 刻的回合计为全天。

## 正式评测

在课程原生 `survive_day` 的 10 个固定种子上，**V7.5-Compliant 活满 9 局，其中 5 局还完成了两件工具的制作、装备和庇护所封顶**。下表统计正式评测中的库存和环境变化。单独录制的回放不计入成绩。

| 策略 | 活满一天 | 存活中位数（刻） | 采木 | 合成 | 制作工具 | 封顶 |
|---|---:|---:|---:|---:|---:|---:|
| `random_macro` | 8/10 | 23,968.5 | 0/10 | 0/10 | 0/10 | 10/10 |
| `V7.5-Compliant` | **9/10** | **23,997.5** | 6/10 | 6/10 | 6/10 | 8/10 |

- 5/10 局造出木镐，6/10 局造出木剑。有工具的 6 局中，5/6 完成封顶。种子 `11 / 47 / 83 / 307 / 607` 均活满一天、造出并分别装备木镐和木剑、完成封顶。
- 取得食物、实际进食、制作并放置火把均为 0/10。唯一死亡发生在种子 `401` 第 9,596 刻。服务端日志记录为苦力怕爆炸，课程分类为 `other`，终局氧气为 300。

## 策略与训练预算

最终策略将五个模块打入一个 **2,367,439 字节（约 2.37 MB）** 的权重文件。`SpatialFCN` 定位目标，`ReachHead` 判断能否够到原木，`SharedSkillHead` 选择合成和装备动作，`SwimBC` 负责涉水。完成工具链或遇险等条件触发交接后，冻结的 `Dual_v2.2` 主干负责余下回合。

示范来自脚本老师。学生先通过行为克隆（BC）学习，再用 DAgger 收集学生走到的状态和老师纠偏标签。PPO 与 DAPG 对照从同一起点出发，DAPG 还在当前轨迹上学习老师标签。

- 主提交训练链的在线强化学习共 **63,762 个决策步 / 100 局**。选用的 `ckpt_75` 位于其中第 19,200 步 / 35 局，已计入总预算。
- 其余四个模块均采用离线监督学习，各新增 **0 局**在线强化学习。历史探索另有独立分支，包括累计 127 局的 `V7.5-DAPG` 消融版本，该版本未用于主提交。

## 推理方式

[submission.py](submission.py) 从文件同级的 `weights/best.pt` 加载权重，使用纯 CPU 和 `eval()`。权重需另行提供，仓库不包含模型文件。推理仅使用标准 64×64 第一视角图像、67 维状态向量与局内记忆，不读取特权网格、实体列表或射线。每次切换到新评测环境时自动调用 `reset()`，清空动作队列和局内状态，重置局部随机数生成器（种子 `0`）。生存主干以温度 `T=0.5` 进行可复现的概率采样。

## 快速运行

在仓库根目录、已配置的 Python 环境中执行。以下命令可直接测试白天脚本，无需训练权重或启动 Minecraft。评测结果写入 `runs/readme-daytime/eval_daytime.json`。

```bash
python scripts/mcrl.py eval --env mock --agent daytime --seeds 11 \
  --action-repeat 1 --workers 1 --run runs/readme-daytime
```

已验证的真机环境为 x86_64 Linux / WSL2、Python 3.8、JDK 8、Xvfb、NumPy 1.23.5 和 PyTorch 2.4.1 CPU 版。真机运行还需要从课程渠道获取 `minerl-0.4.4-cp38-cp38-linux_x86_64.whl`。其余 Python 依赖见 [requirements.txt](requirements.txt)。

## 代码入口

| 用途 | 入口 |
|---|---|
| 白天基线、老师的采集与庇护逻辑 | [agents.py](mc_rl/agents.py) · [expert.py](mc_rl/expert.py) |
| 示范采集、BC、DAgger、PPO 与 DAPG 损失 | [imitation.py](mc_rl/imitation.py) · [ppo.py](mc_rl/ppo.py) |
| 训练、评测和回放命令 | [mcrl.py](scripts/mcrl.py) |
| 十种子真机调度、超时记录与断点续跑 | [run_real_eval.py](scripts/run_real_eval.py) |
| 提交入口 | [submission.py](submission.py) · [融合策略与换局重置](mc_rl/agents.py) |

课程框架来自 [SeasonMist/Homework2-MC v1.2.0](https://github.com/SeasonMist/Homework2-MC/tree/v1.2.0)，原始版权声明保留于 [MIT 许可证](LICENSE)。
