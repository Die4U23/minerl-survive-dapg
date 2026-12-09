"""评测接口 agent(observation, env) -> action 的几种实现。

- PolicyAgent：学到的网络（只用标准观测），内部自己维护 EpisodeMemory 和宏动作展开。
- DaytimeScript：作业要求的白天脚本基线（太阳亮时转向挥击到有原木，合成到工作台后蹲下）。
- RandomMacroAgent：在合法宏动作里均匀随机，作为“去掉学习模块”的消融对照。
宏动作会展开成多个底层动作；评测接口每次只要一个，所以这里排队逐个发出。
"""

import numpy as np

from mc_rl.features import EpisodeMemory, pov_array, snapshot, vectorize
from mc_rl.macros import MACROS, action_mask, expand
from mc_rl.task_env import merge_action
from mc_rl.tasks import TASK_INDEX, TASKS


TRAIN_REPEAT = 8  # 训练时的动作重复；评测环境的 action_repeat 不同时在这里补齐
HIGH_LEVEL = ("craft", "equip", "place", "nearbyCraft", "nearbySmelt")


class MacroAgent:
    """把“选宏动作”的策略包装成评测接口 agent(observation, env) -> action。

    - 每个新环境（survive_day.evaluate 每个种子新建一个环境）自动重置记忆，避免上一局的时钟、出生点、工作台位置串进来。
    - 宏动作按训练时的 8 刻/拍展开；评测环境 action_repeat=1 时把每拍拆成 8 个底层动作发出
      （合成/装备/放置只在第一刻发），所以 action_repeat=1 和 8 下行为一致。
    """

    def __init__(self, task="survive_day", action_repeat=TRAIN_REPEAT, pov_size=64, dig_pulses=6):
        self.task_index = TASK_INDEX[task]
        self.action_repeat = action_repeat
        self.dig_pulses = dig_pulses
        # 评测脚本读这个属性决定给多大的画面；老提交没有时用默认 64。
        self.pov_size = pov_size
        self._env = None
        self.reset()

    def reset(self):
        self.mem = EpisodeMemory()
        self.queue = []
        self.prev_state = None
        self.pending = None
        self.macros = []
        self._last_place = None
        self.safety_actions = 0

    def _action(self, override, observation, env):
        item = override.get("place")
        if item and item != "none":
            self._last_place = (item, snapshot(observation, self.mem))
        return merge_action(env.action_space.no_op(), override)

    def choose(self, observation, state):
        raise NotImplementedError

    def _emit(self, steps, repeat):
        factor = max(1, TRAIN_REPEAT // max(1, int(repeat)))
        out = []
        for override in steps:
            for copy in range(factor):
                if copy == 0:
                    out.append(override)
                else:
                    out.append({k: v for k, v in override.items() if k not in HIGH_LEVEL})
        return out

    def __call__(self, observation, env):
        if env is not self._env:
            self.reset()
            self._env = env
        repeat = getattr(env, "action_repeat", 1)
        if self.mem.spawn is None:
            self.mem.observe(snapshot(observation))
        if self._last_place is not None:
            item, before = self._last_place
            after = snapshot(observation, self.mem)
            consumed = after.get(item, 0) < before.get(item, 0)
            if consumed:
                if item == "crafting_table":
                    self.mem.place_table(before)
                elif item == "furnace":
                    self.mem.place_furnace(before)
                elif item in ("dirt", "cobblestone") and self.pending == "seal_above":
                    self.mem.sealed += 1
            # repeat=1 时服务端背包确认可能迟一两刻；保留到这一拍的排队动作结束。
            if consumed or not self.queue:
                self._last_place = None
        if self.queue:
            return self._action(self.queue.pop(0), observation, env)
        state = snapshot(observation, self.mem)
        if self.pending is not None and self.prev_state is not None:
            macro = self.pending
            self.mem.observe(state)
            state = snapshot(observation, self.mem)
        name = self.choose(observation, state)
        self.macros.append(name)
        self.pending = name
        self.prev_state = state
        steps = expand(name, state, TRAIN_REPEAT, self.dig_pulses)
        self.mem.ticks += TRAIN_REPEAT * len(steps)
        self.mem.decisions += 1
        actions = self._emit(steps, repeat)
        self.queue = actions[1:]
        return self._action(actions[0], observation, env)


class PolicyAgent(MacroAgent):
    def __init__(self, model, task="survive_day", device="cpu", deterministic=False, seed=0,
                 pov_size=64, water_guard=False, temperature=1.0, dig_pulses=6, conf_threshold=None):
        if temperature <= 0 or not np.isfinite(temperature):
            raise ValueError("temperature must be finite and positive")
        self.model = model.to(device).eval()
        self.device = device
        self.deterministic = deterministic
        if conf_threshold is not None and not 0 < conf_threshold <= 1:
            raise ValueError("conf_threshold must be in (0, 1]")
        self.conf_threshold = conf_threshold
        self.temperature = temperature
        self.water_guard = water_guard
        self.seed = seed
        super().__init__(task, pov_size=pov_size, dig_pulses=dig_pulses)

    def reset(self):
        super().reset()
        self.rng = np.random.default_rng(self.seed)

    def choose(self, observation, state):
        import torch

        if self.water_guard and state["air"] < 280:
            self.safety_actions += 1
            return "forward_jump"

        from mc_rl.models import to_tensors

        batch = {
            "vec": vectorize(state, self.task_index, len(TASKS))[None],
            "pov": pov_array(observation, self.pov_size)[None],
            "mask": action_mask(state)[None],
        }
        with torch.no_grad():
            logits, _ = self.model(to_tensors(batch, self.device))
            if self.deterministic or (self.conf_threshold is not None and
                                      logits[0].double().softmax(-1).max().item() >= self.conf_threshold):
                return MACROS[int(logits[0].argmax())]
            probs = (logits[0].double() / self.temperature).softmax(-1).cpu().numpy()
            return MACROS[self.rng.choice(len(probs), p=probs)]


class RandomMacroAgent(MacroAgent):
    def __init__(self, task="survive_day", seed=0, water_guard=False):
        self.rng = np.random.default_rng(seed)
        self.water_guard = water_guard
        super().__init__(task)

    def choose(self, observation, state):
        if self.water_guard and state["air"] < 280:
            self.safety_actions += 1
            return "forward_jump"
        valid = np.nonzero(action_mask(state))[0]
        return MACROS[int(self.rng.choice(valid))]


class DaytimeScript(MacroAgent):
    """作业基线 2：sun > 0.5 时转向并挥击直到有原木；合成木板、木棍、工作台；然后蹲下。"""

    def __init__(self, task="survive_day"):
        super().__init__(task)

    def reset(self):
        super().reset()
        self.turns = 0

    def choose(self, observation, state):
        # TODO(学生) 1：用库存确认合成成功；搜寻节奏只用于没有材料时。
        if state["crafting_table"] or state["sun"] <= 0.5:
            return "sneak"
        if not state["stick"] and state["planks"] >= 2:
            return "craft_stick"
        if state["stick"] and state["planks"] >= 4:
            return "craft_table"
        if state["log"]:
            return "craft_planks"

        # 连续挥击足够久才打得断原木。每圈换一个搜索位置。
        search = ("chop", "chop", "turn_right")
        position = self.turns % (24 * len(search) + 3)
        self.turns += 1
        if position >= 24 * len(search):
            return "forward"
        return search[position % len(search)]
