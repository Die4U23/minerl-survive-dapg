"""评测接口 agent(observation, env) -> action 的几种实现。

- PolicyAgent：学到的网络（只用标准观测），内部自己维护 EpisodeMemory 和宏动作展开。
- DaytimeScript：作业要求的白天脚本基线（太阳亮时转向挥击到有原木，合成到工作台后蹲下）。
- RandomMacroAgent：在合法宏动作里均匀随机，作为“去掉学习模块”的消融对照。
宏动作会展开成多个底层动作；评测接口每次只要一个，所以这里排队逐个发出。
"""

from collections import deque
from copy import deepcopy
import random
import math

import numpy as np
import torch
from torch import nn

from mc_rl.features import EpisodeMemory, pov_array, snapshot, vectorize
from mc_rl.macros import MACROS, action_mask, expand
from mc_rl.task_env import merge_action
from mc_rl.tasks import TASK_INDEX, TASKS


TRAIN_REPEAT = 8  # 训练时的动作重复；评测环境的 action_repeat 不同时在这里补齐
HIGH_LEVEL = ("craft", "equip", "place", "nearbyCraft", "nearbySmelt")


def _expand_macro(name, state, repeat, dig_pulses):
    """Keep the stock v1.2.0 three-argument API, including in a clean submission."""
    steps = expand(name, state, repeat)
    if name != "dig_down" or dig_pulses == 6:
        return steps
    # The last six pulses are attacks. Retain the first one (aim + attack).
    prefix = steps[:-6]
    if dig_pulses == 1 and prefix:
        # Match the training macro: maximize clearance after a half-block crouch.
        x, z = state["x"] % 1, state["z"] % 1

        def clearance(angle):
            u, v = x + .5 * math.cos(angle), z + .5 * math.sin(angle)
            return min(u, 1-u, v, 1-v)

        angle = max((i * math.pi / 8 for i in range(16)), key=clearance)
        yaw = math.degrees(math.atan2(-math.cos(angle), math.sin(angle)))
        turn = (yaw - state["yaw"] + 180) % 360 - 180
        prefix[0]["camera"] = np.array([0, turn / repeat], dtype=np.float32)
    return prefix + [steps[-6]] + [{"attack": 1}] * (dig_pulses - 1)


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
        steps = _expand_macro(name, state, TRAIN_REPEAT, self.dig_pulses)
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
        self.decoder = None
        if isinstance(model, DualStreamPolicy):
            if torch.device(device).type != "cpu":
                raise ValueError("The frozen dual-stream decoder requires CPU inference")
            self.decoder = DualDecoder(model)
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
        if self.decoder is not None:
            self.decoder.reset(self.rng)
        if isinstance(self.model, TaskGatedMoEPolicy):
            self.observation_memory = ObservationMemory()

    def choose(self, observation, state):
        import torch

        if self.decoder is not None:
            index = self.decoder.act(vectorize(state, self.task_index),
                                     pov_array(observation, self.pov_size),
                                     self.temperature, self.deterministic)
            return MACROS[index]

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
            inputs = to_tensors(batch, self.device)
            if isinstance(self.model, TaskGatedMoEPolicy):
                memory = self.observation_memory.observe(batch["vec"][0])
                inputs["memory"] = torch.as_tensor(memory[None], device=self.device)
            logits, _ = self.model(inputs)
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


class ObservationMemory:
    """One world's causal summaries at macro-decision boundaries, rebuilt identically for demonstrations."""

    size = 5

    def __init__(self):
        self.reset()

    def reset(self):
        self.max_dist = 0.0
        self.station = self.previous = self.inventory = None
        self.surface_y = 0.0
        self.no_move = self.no_item = 0

    def observe(self, vec):
        # features.vectorize stores relative height and radius, yaw and the bearing home.
        radius, y = float(vec[10]) * 32, float(vec[9]) * 8
        sin_yaw, cos_yaw = vec[16:18]
        sin_home, cos_home = vec[52:54]
        pos = np.array([radius * (sin_yaw*cos_home + cos_yaw*sin_home),
                        -radius * (cos_yaw*cos_home - sin_yaw*sin_home)])
        inv = np.concatenate((vec[18:33], vec[61:67]))
        if self.station is None or np.linalg.norm(pos - self.station) > 1.5:
            self.station, self.surface_y = pos.copy(), y
        self.surface_y = max(self.surface_y, y)
        position = np.asarray((pos[0], y, pos[1]))
        if self.previous is not None:
            self.no_move = self.no_move + 1 if np.linalg.norm(position - self.previous) < .15 else 0
            self.no_item = self.no_item + 1 if np.array_equal(inv, self.inventory) else 0
        self.previous, self.inventory = position, inv
        self.max_dist = max(self.max_dist, radius)
        return np.asarray([self.max_dist / 32, float(self.max_dist >= 24),
                           (self.surface_y - y) / 8, np.log1p(self.no_move) / 4,
                           np.log1p(self.no_item) / 4], dtype=np.float32)


class _TaskExpert(nn.Module):
    def __init__(self, base, warm_start=False, home_bearing=False, mask_task_bits=False):
        super().__init__()
        self.pov = deepcopy(base.pov)
        self.trunk = deepcopy(base.trunk)
        self.pi, self.v = deepcopy(base.pi), deepcopy(base.v)
        width = base.vec_hidden
        self.home_bearing = home_bearing
        self.mask_task_bits = mask_task_bits
        inputs = 67 + ObservationMemory.size + (4 if home_bearing else 0)
        self.state = nn.Sequential(nn.Linear(inputs, width),
                                   nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, width),
                                   nn.LayerNorm(width), nn.ReLU())
        self.base_state = deepcopy(base.vec) if warm_start else None
        if warm_start:
            # Zero residual at initialization preserves the copied nightfall network.
            nn.init.zeros_(self.state[-2].weight)
            nn.init.zeros_(self.state[-2].bias)
            self.state[-1] = nn.Identity()

    def encode(self, obs):
        vec = obs["vec"]
        if self.mask_task_bits:
            vec = vec.clone()
            vec[:, TaskGatedMoEPolicy.task_columns] = 0
        features = [vec, obs["memory"]]
        if self.home_bearing:
            # Columns 52–53 encode the spawn-relative bearing in the player's yaw frame.
            sine, cosine = obs["vec"][:, 52:54].unbind(dim=1)
            angle = torch.atan2(sine, cosine) / np.pi
            features.append(torch.stack((sine, cosine, angle, obs["memory"][:, 1]), dim=1))
        state = self.state(torch.cat(features, dim=-1))
        if self.base_state is not None:
            state = state + self.base_state(obs["vec"])
        return self.trunk(torch.cat([self.pov(obs["pov"]), state], dim=1))

    def forward(self, obs):
        h = self.encode(obs)
        return self.pi(h), self.v(h).squeeze(-1)


class TaskGatedMoEPolicy(nn.Module):
    """Single state dict. Slot zero preserves the course policy; unused specialists are absent."""
    task_columns = (*range(42, 52), 58, 59, 60)
    slot_names = ("survive", "explore", "homing", "shelter", "nightfall",
                  "tools", "torch", "hunt_eat", "cook", "combat")
    task_slots = (1, 5, 5, 5, 7, 7, 3, 4, 0, 6, 2, 9, 8)

    def __init__(self, base, slots=(), homing_bearing=False, mask_task_bits=False):
        super().__init__()
        if (base.arch, base.vec_dim, base.num_actions) != ("cnn", 67, 33):
            raise ValueError("Expected the course 67-input, 33-action CNN")
        self.survive = deepcopy(base).requires_grad_(False).eval()
        self.pov_size = base.pov_size
        self.homing_bearing = homing_bearing
        self.mask_task_bits = mask_task_bits
        self.experts = nn.ModuleDict()
        self.register_buffer("routes", torch.tensor(self.task_slots), persistent=False)
        for slot in slots:
            self.add_slot(slot)

    def add_slot(self, slot):
        if slot not in range(1, len(self.slot_names)) or str(slot) in self.experts:
            raise ValueError("Invalid or already initialized specialist slot")
        expert = _TaskExpert(self.survive, warm_start=slot == 4,
                             home_bearing=slot == 2 and self.homing_bearing,
                             mask_task_bits=slot == 5 and self.mask_task_bits)
        self.experts[str(slot)] = expert.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        self.survive.eval()
        return self

    def forward(self, obs):
        bits = obs["vec"][:, self.task_columns]
        if ((bits != 0) & (bits != 1)).any() or (bits.sum(1) > 1).any():
            raise ValueError("Expected one active task bit or the all-zero survival fallback")
        slots = torch.where(bits.any(dim=1), self.routes[bits.argmax(1)], 0)
        if not slots.any():
            return self.survive(obs)
        logits = obs["vec"].new_empty((len(bits), 33))
        values = obs["vec"].new_empty(len(bits))
        for slot in slots.unique().tolist():
            selected = slots == slot
            part = {k: v[selected] for k, v in obs.items()}
            if slot == 0:
                z, val = self.survive(part)
            else:
                if str(slot) not in self.experts:
                    raise ValueError(f"Specialist slot {slot} is not initialized")
                z, val = self.experts[str(slot)](part)
                if "mask" in part:
                    z = z.masked_fill(~part["mask"], -1e8)
            logits[selected], values[selected] = z, val
        return logits, values

    def save_bundle(self, path):
        torch.save({"format": "task_gated_v1", "base": self.survive.config(),
                    "homing_bearing": self.homing_bearing,
                    "mask_task_bits": self.mask_task_bits,
                    "slots": [int(k) for k in self.experts], "state_dict": self.state_dict()}, path)

    @classmethod
    def load_bundle(cls, path):
        data = _read_bundle(path, "cpu")
        if data.get("format") != "task_gated_v1":
            raise ValueError("Unknown task-gated checkpoint")
        return cls.from_payload(data)

    @classmethod
    def from_payload(cls, data):
        from mc_rl.models import ActorCritic
        model = cls(ActorCritic(**data["base"]), data["slots"],
                    homing_bearing=data.get("homing_bearing", False),
                    mask_task_bits=data.get("mask_task_bits", False))
        model.load_state_dict(data["state_dict"])
        return model.eval()


def _read_bundle(path, device):
    # Same archive restrictions as the release loader, also on a pristine v1.2.0.
    from zipfile import ZipFile
    with open(path, "rb") as stream:
        if stream.read(4) != b"PK\x03\x04":
            raise ValueError("Expected a modern state-dict checkpoint")
        with ZipFile(stream) as archive:
            names = archive.namelist()
            if any(n.endswith("/constants.pkl") for n in names) or not any(
                    n.endswith("/data.pkl") for n in names):
                raise ValueError("Expected a state-dict checkpoint")
        stream.seek(0)
        return torch.load(stream, map_location=device, weights_only=True)


def load_checkpoint(path, device="cpu", upgrade=False):
    """Inference entry point that also works without replacing the course models.py."""
    data = _read_bundle(path, device)
    if "swim_best" in data and "dual_v2_2" in data:
        if torch.device(device).type != "cpu":
            raise ValueError("UnifiedV75Policy requires CPU inference")
        return UnifiedV75Policy(data).eval().requires_grad_(False), {"temperature": .5, "seed": 0}
    if data.get("format") == "task_gated_v1" or "head.cols" in data["state_dict"]:
        return _load_special(data, device)
    from mc_rl.models import load_checkpoint as load_course
    return load_course(path, device, upgrade)


def _load_special(data, device):
    from mc_rl.models import ActorCritic
    if data.get("format") == "task_gated_v1":
        return TaskGatedMoEPolicy.from_payload(data).to(device), data.get("extra", {})
    model = DualStreamPolicy(ActorCritic(**data["config"])).to(device)
    model.load_state_dict(data["state_dict"])
    meta = {k: data[k] for k in ("temperature", "seed", "dig_pulses")}
    return model.eval().requires_grad_(False), meta


def _canonical(vec):
    out = vec.clone()
    empty = (vec[:, 42:52] == 0).all(1) & (vec[:, 58:61] == 0).all(1)
    out[:, 50] = torch.where(empty, torch.ones_like(vec[:, 50]), vec[:, 50])
    return out


class SharedSkillHead(nn.Module):
    """Only inventory, hand, remembered facilities and task identity enter the head."""
    def __init__(self):
        super().__init__()
        columns = [13, *range(18, 42), 57, *range(61, 67), *range(42, 52), 58, 59, 60]
        self.register_buffer("cols", torch.tensor(columns, dtype=torch.long))
        self.trunk = nn.Sequential(nn.Linear(45, 64), nn.ReLU())
        self.skill = nn.Linear(64, 9)
        self.gate = nn.Linear(64, 9)

    def forward(self, vec):
        hidden = self.trunk(_canonical(vec).index_select(1, self.cols))
        return self.skill(hidden), self.gate(hidden)


class DualStreamPolicy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.pov_size = base.pov_size
        self.head = SharedSkillHead()
        self.register_buffer("tau", torch.ones(9))

    def forward(self, obs):
        """Base logits and value. DualDecoder performs stateful skill arbitration."""
        return self.base({**obs, "vec": _canonical(obs["vec"])})


def standard_obs_legal_mask(v, held_other=False):
    """Scalar mask from the standard 67-vector, with log1p(count) / 3 inventory."""
    log, pl, stick, table, pick, sword, dirt, cobble, coal, torches, furnace = (
        np.rint(np.expm1(v[18:29] * 3)).tolist())
    meat = v[29:33] > 0
    extra = v[61:67] > 0
    held = (meat & (v[37:41] > .5)).any() or (held_other and v[41] > .5 and extra.any())
    near = v[13] > .5
    raw = meat[:2].any() or extra[:2].any() or extra[4]
    return np.array([True] * 15 + [
        log, pl >= 2, pl >= 4, coal and stick, table,
        near and pl >= 3 and stick >= 2, near and pl >= 2 and stick,
        sword and not v[35], pick and not v[34],
        (meat.any() or extra.any()) and not held, held and v[1] < 1,
        True, dirt or cobble, torches, near and cobble >= 8, furnace,
        v[57] > .5 and raw and (log or pl or coal), True], dtype=bool)


class DualDecoder:
    """A learned takeover leaves the base sampler's local random stream untouched."""
    def __init__(self, model):
        self.model = model
        self.tau = model.tau.detach().numpy()

    def reset(self, rng):
        self.rng = rng
        self.held = self.take = False
        self.previous = -1
        self.signature = self.last = self.choice = self.probs = None
        self.retries = 0
        self.blocked = False
        self.prob = 0.

    def observe(self, v):
        self.held = bool(v[41] > .5 and (self.held or self.previous == 24) and np.any(v[61:] > 0))
        signature = (v[18:42].tobytes(), v[61:].tobytes())
        position = v[[9, 10, 52, 53, 54]]
        if signature != self.signature:
            self.retries, self.blocked = 0, False
        elif 15 <= self.previous <= 25:
            self.retries += 1
            self.blocked = self.blocked or self.retries >= 2
        if self.blocked and self.last is not None and np.linalg.norm(position - self.last) > .05:
            self.retries, self.blocked = 0, False
        self.signature, self.last = signature, position

    def base_input(self, vec):
        return vec

    @torch.no_grad()
    def act(self, vec, pov, temperature=.5, deterministic=False):
        self.observe(vec)
        mask = standard_obs_legal_mask(vec, self.held)
        x = torch.from_numpy(vec[None])
        self.take, self.choice, self.prob = False, None, 0.
        legal = mask[15:24]
        if not self.blocked and legal.any():
            scores, gate = self.model.head(x)
            j = int(np.where(legal, scores.numpy()[0], -np.inf).argmax())
            self.choice = j + 15
            self.prob = gate.sigmoid()[0, j].item()
            self.take = self.tau[j] < 1 and self.prob >= self.tau[j]
        if self.take:
            action = self.choice
            self.probs = None
        else:
            obs = dict(vec=self.base_input(x), pov=torch.from_numpy(pov[None]), mask=torch.from_numpy(mask[None]))
            with torch.backends.mkldnn.flags(enabled=False):
                logits, _ = self.model(obs)
            self.probs = (logits[0].double() / temperature).softmax(0).numpy()
            action = int(self.probs.argmax() if deterministic else self.rng.choice(len(mask), p=self.probs))
        if self.previous != action:
            self.retries = 0
        self.previous = action
        return action


# V7.5 visual and swimming experts
def _spatial_input(p):
    rgb = p.permute(0, 3, 1, 2).float() / 255
    v, i = rgb.max(1)
    d = v - rgb.amin(1)
    q = d.clamp_min(1e-06)
    r, g, b = rgb.unbind(1)
    h = torch.where(i == 0, (g - b) / q, torch.where(i == 1, 2 + (b - r) / q, 4 + (r - g) / q))
    return (torch.cat([rgb, torch.stack([h / 6 % 1, d / v.clamp_min(1e-06), v], 1)], 1) * 2 - 1).contiguous(memory_format=torch.channels_last)


def _spatial_block(c, k, s):
    return nn.Sequential(nn.Conv2d(c, k, 4 if s == 2 else 3, s, 1, bias=False), nn.BatchNorm2d(k), nn.SiLU())


class SpatialFCN(nn.Module):

    def __init__(self, n=1):
        super().__init__()
        self.body = nn.Sequential(_spatial_block(6, 16, 2), _spatial_block(16, 24, 2), _spatial_block(24, 32, 1), _spatial_block(32, 48, 2), _spatial_block(48, 48, 1))
        self.head = nn.Conv2d(48, n, 1)

    def forward(self, x):
        return self.head(self.body(x))


class DenseFCN(SpatialFCN):

    def __init__(self):
        super().__init__(4)
        self.aim = nn.Conv2d(48, 4, 2)

    def forward(self, x):
        h = self.body(x)
        return (self.head(h), self.aim(h[:, :, 3:5, 3:5])[:, :, 0, 0])


@torch.inference_mode()
def _spatial_predict(net, p):
    z, a = net(_spatial_input(p))
    return (z.sigmoid(), a.sigmoid())


def _reach_features(net, pov, pitch):
    h = net.body(_spatial_input(pov))
    m = net.head(h).sigmoid()
    cross = net.aim(h[:, :, 3:5, 3:5])[:, :, 0, 0]
    feat = torch.cat((h[:, :, 2:6, 2:6].flatten(1), m[:, 0].flatten(1), cross[:, :1], pitch.reshape(-1, 1)), 1)
    return (m, cross, feat)


class ReachHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(nn.Dropout(0.15), nn.Linear(834, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, x):
        return self.residual(x).flatten() + 0.65 * x[:, -2]


@torch.inference_mode()
def predict_reach(net, head, pov, pitch):
    m, c, x = _reach_features(net, pov, pitch)
    return (m, c.sigmoid(), head(x).sigmoid())


class SwimState:
    """Recover radial motion from standard heading and home-relative bearing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None

    def features(self, rgb, v):
        assert type(rgb) == np.ndarray and rgb.shape == (64, 64, 3) and (rgb.dtype == np.uint8)
        assert type(v) == np.ndarray and v.shape == (67,) and (v.dtype == np.float32)
        air = float(v[3])
        pitch = float(v[8])
        dy = 8 * float(v[9])
        r = 32 * float(v[10])
        az = math.atan2(v[16], v[17]) + math.atan2(v[52], v[53])
        pos = complex(math.sin(az), -math.cos(az)) * r
        stuck = float(v[15] >= 0.125)
        if self.prev is None:
            delta = disp = drop = 0.0
        else:
            oldair, oldy, oldpos, oldr = self.prev
            delta = dy - oldy
            disp = abs(pos - oldpos)
            if max(r, oldr) >= 128:
                disp = 0.0 if stuck else max(0.8, disp)
            drop = float(air < oldair - 0.0001)
        self.prev = (air, dy, pos, r)
        wet = float(round(air * 300) < 295)
        return np.array([air, drop, wet, pitch, stuck, min(disp / 2.0, 1.0), max(-1.0, min(1.0, delta / 2.0))], np.float32)


def _swim_input(p):
    rgb = p.permute(0, 3, 1, 2).float() / 255.0
    r, g, b = rgb.unbind(1)
    hi = torch.maximum(torch.maximum(r, g), b)
    lo = torch.minimum(torch.minimum(r, g), b)
    d = hi - lo
    q = d.clamp_min(1e-06)
    h = torch.where(hi == r, (g - b) / q, torch.where(hi == g, 2 + (b - r) / q, 4 + (r - g) / q))
    h = torch.where(h < 0, h + 6, h) / 6
    hsv = torch.stack((h, d / hi.clamp_min(1e-06), hi), 1)
    return (torch.cat((rgb, hsv), 1) * 2 - 1).contiguous(memory_format=torch.channels_last)


def _swim_block(a, b, k=3):
    return nn.Sequential(nn.Conv2d(a, b, k, 2, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class SwimPolicy(nn.Module):

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(_swim_block(6, 8, 4), _swim_block(8, 12), _swim_block(12, 16), _swim_block(16, 24))
        self.joint = nn.Sequential(nn.Linear(24 * 16 + 7, 64), nn.SiLU())
        self.actor = nn.Linear(64, 7)
        self.critic = nn.Linear(64, 1)

    def forward(self, rgb, x):
        assert x.ndim == 2 and x.shape[1] == 7
        h = self.cnn(_swim_input(rgb)).flatten(1)
        y = self.joint(torch.cat([h, x], 1))
        return (self.actor(y), self.critic(y).flatten())


@torch.inference_mode()
def _swim_predict(m, p, x):
    assert p.shape == (64, 64, 3) and x.shape == (7,) and (not m.training)
    z, v = m(torch.from_numpy(p[None]), torch.from_numpy(x[None]))
    return (z[0], float(v[0]))
_Y, _X = np.mgrid[-3.5:4, -3.5:4]
_PRIOR = 1 / (1 + 0.24 * _X * _X + 0.16 * _Y * _Y)


def _angle(a):
    return (a + 180) % 360 - 180


def _position(v):
    yaw = math.atan2(v[16], v[17])
    home = yaw + math.atan2(v[52], v[53])
    d = 32 * float(v[10])
    return (complex(d * math.sin(home), -d * math.cos(home)), math.degrees(yaw))


class HierarchicalFCNAgent:
    """Track a tree with spatial heatmaps. Require reach confidence before striking."""

    def __init__(self, fcn, head, skills, threshold):
        self.fcn, self.head, self.skills, self.threshold = (fcn, head, skills, threshold)
        self.reset()

    def reset(self):
        self.rng = random.Random(0)
        self.history = deque(maxlen=21)
        self.plan = deque()
        self.steps = self.logs = self.gains = self.misses = self.sweep = self.turns = 0
        self.last = -1
        self.signature = self.last_path = self.lock = self.blocked = None
        self.cool = self.walk = self.scan_walk = self.fail = self.shift = 0
        self.mode = 'reset'
        self.adjusted = self.crafting = False
        self.prev = None
        self.maps = self.axis = self.local = self.reach = self.net20 = None
        self.trigger = None

    @torch.inference_mode()
    def sense(self, pov, v):
        m, c, q = predict_reach(self.fcn, self.head, torch.from_numpy(np.ascontiguousarray(pov[None])), torch.from_numpy(v[8:9]))
        local = np.zeros((3, 3), np.float32)
        local[1, 1] = float(c[0, 0])
        if m[0, 0, 2:6, 2:6].max() > 0.35:
            a = np.pad(pov, ((4, 4), (4, 4), (0, 0)), mode='edge')
            batch = np.stack([a[i:i + 64, j:j + 64] for i in (0, 4, 8) for j in (0, 4, 8)])
            _, z = _spatial_predict(self.fcn, torch.from_numpy(batch))
            local = z[:, 0].numpy().reshape(3, 3)
        return (m[0].numpy(), c[0].numpy(), local, float(q[0]))

    def send(self, a, mode):
        assert a != 12 or self.reach >= self.threshold
        self.mode = mode
        self.last = int(a)
        return self.last

    def escape(self, path, yaw):
        self.trigger = 'repeat-' + path if self.last_path == path else path
        self.last_path = path
        self.blocked = self.lock if self.lock is not None else yaw
        self.cool = self.steps + 10
        self.lock = None
        direction = self.rng.choice((-1, 1))
        degrees = self.rng.choice((90, 105, 120, 135, 150))
        big, small = (6, 4) if direction < 0 else (7, 5)
        self.plan = deque([big] * (degrees // 60) + [small] * (degrees % 60 // 15))
        self.walk = self.rng.randint(6, 8)
        self.history.clear()
        self.misses = self.turns = self.sweep = self.scan_walk = 0
        self.adjusted = False

    def act(self, pov, v, features):
        assert v.shape == (67,) and pov.shape == (64, 64, 3)
        self.maps, self.axis, self.local, self.reach = features
        heat = self.maps[0]
        pos, yaw = _position(v)
        pitch = float(v[8] * 90)
        moved = abs(pos - self.prev) if self.prev is not None else 0
        # Beyond the radius cap, only the standard stationary counter is reliable.
        if v[10] >= 4:
            moved = 0.0 if v[15] > 0 else 0.15
        self.prev = pos
        self.steps += 1
        self.trigger = None
        logs = int(round(np.expm1(3 * v[18])))
        gain = logs > self.logs
        if gain:
            self.gains += logs - self.logs
            self.misses = self.walk = self.turns = self.scan_walk = self.sweep = 0
            self.adjusted = False
            self.last_path = None
            self.plan.clear()
        elif self.last == 12:
            self.misses += 1
        self.logs = logs
        self.history.append((pos, self.gains, v[10] >= 4))
        self.net20 = abs(pos - self.history[0][0]) if len(self.history) == 21 else None
        if self.net20 is not None and any((z[2] for z in self.history)):
            self.net20 = None
        stuck = len(self.history) == 21 and self.gains == self.history[0][1] and (v[15] * 8 >= 20 or (self.net20 is not None and self.net20 < 2.5))
        sig = v[18:42].tobytes()
        self.fail = self.fail + 1 if sig == self.signature and 15 <= self.last <= 23 else 0
        self.signature = sig
        if logs >= 3 and v[43] < 0.5:
            if not self.crafting:
                self.plan.clear()
                self.walk = self.scan_walk = 0
            self.crafting = True
        if self.crafting:
            if self.plan:
                return self.send(self.plan.popleft(), 'relocate')
            if self.fail >= 2:
                self.shift += 1
                self.plan.extend([7, 2] if self.shift % 2 else [3, 7])
                return self.send(3, 'relocate')
            a = _select_recipe(self.skills, v)
            if a is not None:
                return self.send(a, 'skill')
            return self.send(2 if self.steps % 6 else 7, 'reposition')
        if self.adjusted:
            self.escape('blocked', yaw)
        elif self.misses >= 3:
            self.adjusted = True
            return self.send(10 if abs(pitch) > 8 and moved < 0.15 else 1, 'micro')
        elif stuck:
            self.escape('window', yaw)
        elif self.turns >= 6:
            self.escape('turns', yaw)
        if self.plan:
            return self.send(self.plan.popleft(), 'escape-turn')
        if self.walk:
            self.walk -= 1
            return self.send(2, 'escape-walk')
        if self.steps <= self.cool and abs(_angle(yaw - self.blocked)) < 35:
            return self.send(6 if _angle(yaw - self.blocked) < 0 else 7, 'cooldown')
        if self.last == 12 and (not gain) and (self.reach < self.threshold):
            return self.send(2 if v[15] > 0.3 else 1, 'collect')
        if heat.max() < 0.56 and self.axis[0] < 0.48:
            self.turns = 0
            self.lock = None
            if abs(pitch) > 8:
                return self.send(10, 'scan-level')
            if self.scan_walk:
                self.scan_walk -= 1
                return self.send(2, 'transfer')
            self.sweep += 1
            if self.sweep >= 6:
                self.sweep = 0
                if self.last_path == 'scan':
                    self.escape('scan', yaw)
                    return self.send(self.plan.popleft(), 'escape-turn')
                self.last_path = 'scan'
                self.scan_walk = 5
                return self.send(2, 'transfer')
            return self.send(7, 'scan')
        self.sweep = self.scan_walk = 0
        score = _PRIOR * heat ** 3
        r, c = np.unravel_index(score.argmax(), (8, 8))
        w = score * np.exp(-0.6 * ((_X - _X[r, c]) ** 2 + (_Y - _Y[r, c]) ** 2))
        dx = float((w * _X).sum() / max(w.sum(), 1e-08))
        dy = float((w * _Y).sum() / max(w.sum(), 1e-08))
        if self.local.max() > 0.55 and self.local.max() > self.axis[0] + 0.18:
            i, j = np.unravel_index(self.local.argmax(), (3, 3))
            dx, dy = ((j - 1) * 0.6, (i - 1) * 0.6)
        near = heat[3:5, 3:5]
        self.lock = yaw + dx * 9
        if self.steps <= self.cool and abs(_angle(self.lock - self.blocked)) < 35:
            return self.send(6 if _angle(yaw - self.blocked) < 0 else 7, 'cooldown')
        if self.reach >= self.threshold and (near.max() >= 0.56 or self.axis[0] > 0.53):
            self.turns = 0
            return self.send(12, 'strike')
        centered = self.axis[0] > 0.53 or (near.mean() > 0.72 and abs(dx) < 0.46 and (abs(dy) < 0.58))
        if not centered and abs(dx) > 0.37 and (abs(dx) >= abs(dy) * 0.62):
            a = (6 if dx < 0 else 7) if abs(dx) > 1.65 else 4 if dx < 0 else 5
            if (self.last, a) not in ((4, 5), (5, 4), (6, 7), (7, 6)):
                self.turns += 1
                return self.send(a, 'align-x')
        if not centered and abs(dy) > 0.41 and (abs(pitch + np.sign(dy) * 15) <= 90):
            a = 8 if dy < 0 else 9
            if (self.last, a) not in ((8, 9), (9, 8)):
                self.turns += 1
                return self.send(a, 'align-y')
        self.turns = 0
        if abs(pitch) > 38 and self.last not in (8, 9) and (near.mean() < 0.3):
            return self.send(10, 'level')
        return self.send(2 if v[15] > 0.15 or (self.last == 1 and moved < 0.15) else 1, 'approach')
_TABLE_THRESHOLD = 0.05


def _frozen(model, d):
    model.load_state_dict(d)
    return model.eval().requires_grad_(False)


def _canonical_vector(v):
    if not v[[*range(42, 52), *range(58, 61)]].any():
        v = v.copy()
        v[50] = 1
    return v


@torch.inference_mode()
def _select_recipe(model, v):
    v = _canonical_vector(v)
    if not v[50]:
        z, g = model(torch.from_numpy(v[None]))
        legal = standard_obs_legal_mask(v)[15:24]
        j = int(np.where(legal, z[0].numpy(), -np.inf).argmax())
        return 15 + j if legal[j] and float(g[0, j].sigmoid()) > 0.4 else None
    inp = v
    # Calibrate the recipe logits without changing the hand used by the mask.
    if v[34:41].any():
        inp = v.copy()
        inp[33:42] = 0
        inp[33] = 1
    z, g = model(torch.from_numpy(inp[None]))
    legal = standard_obs_legal_mask(v)[15:24]
    if v[21] > 0 or v[13] > 0.5 or (v[22] > 0 and v[23] > 0):
        legal[2] = False
    j = int(np.where(legal, z[0].numpy(), -np.inf).argmax())
    return 15 + j if legal[j] and float(g[0, j].sigmoid()) > (_TABLE_THRESHOLD if j == 2 else 0.1) else None


def _danger(v, t, prev):
    y = 8 * float(v[9])
    if v[0] < 1:
        return 'injury'
    if prev is not None and 0 < t - prev[0] <= 8 and (prev[1] - y >= 4):
        return 'drop4'
    if y <= -8 and v[15] * 8 >= 3:
        return 'pit'
    return None


class _Gate:
    """Enter only on oxygen loss. Require five dry, stable decisions to exit."""

    def __init__(self):
        self.dry = self.stall = 0
        self.start = None
        self.recover = self.jump = False
        self.entries = []
        self.exits = []
        self.timeouts = []
        self.turns = []

    def cancel(self, t):
        self.timeouts.append(t)
        self.start = None
        self.jump = False

    def update(self, t, x, w):
        air = round(float(x[0]) * 300)
        move = 2 * float(x[5])
        dy = 2 * float(x[6])
        if self.start is None:
            if air >= 295:
                return False
            self.start = t
            self.entries.append(t)
            self.stall = 0
        else:
            self.stall = self.stall + 1 if move < 0.5 else 0
        if dy <= -1:
            self.recover = True
        elif move >= 0.15 or dy >= 0.15:
            self.recover = False
        good = air == 300 and w < 0.35 and (abs(dy) < 0.13) and (not self.recover)
        self.dry = self.dry + 1 if good else 0
        if self.dry >= 5:
            self.exits.append(t)
            self.start = None
            self.dry = self.stall = 0
            self.jump = False
        return self.start is not None

    def escape(self, t):
        if self.jump:
            self.jump = False
            self.stall = 0
            return 2
        if self.stall >= 4:
            self.turns.append(t)
            self.jump = True
            return 7
        return None


def _align_base(v):
    if round(float(v[11]) * 24000) < 9000 or not (v[22] or v[23] or v[34] or v[35]):
        return v
    u = v.copy()
    u[19:24] = 0
    if v[34] or v[35]:
        u[34:36] = 0
        u[41] = 1
    return u


class _AlignedDecoder(DualDecoder):
    """Apply M4 only after skill arbitration. Legality always uses the original vector."""

    def reset(self, rng):
        super().reset(rng)
        self.aligned = False

    def base_input(self, vec):
        v = vec[0].numpy()
        aligned = _align_base(v)
        self.aligned = aligned is not v
        return torch.from_numpy(aligned[None])


class UnifiedV75Policy(nn.Module):
    """Frozen BC swimmer, daytime vision and a permanent survival handoff.

    The legacy payload key swim_best contains the supervised SwimBC parameters.
    Only the standard image, scalar vector and per-episode memory affect decisions.
    """
    pov_size = 64

    def __init__(self, b):
        super().__init__()
        from mc_rl.models import ActorCritic
        self.swimmer = _frozen(SwimPolicy(), b['swim_best']).to(memory_format=torch.channels_last)
        self.fcn = _frozen(DenseFCN(), b['spatial']).to(memory_format=torch.channels_last)
        self.reach_head = _frozen(ReachHead(), b['reach']['state'])
        self.skills = _frozen(SharedSkillHead(), b['skill'])
        self.land = HierarchicalFCNAgent(self.fcn, self.reach_head, self.skills, b['reach']['threshold'])
        d = b['dual_v2_2']
        if (d['temperature'], d['seed'], d['dig_pulses']) != (0.5, 0, 1):
            raise ValueError('Unexpected survival decoder settings')
        self.survival = _frozen(DualStreamPolicy(ActorCritic(**d['config'])), d['state_dict'])
        self.base = _AlignedDecoder(self.survival)
        self.reset()

    def reset(self):
        self.land.reset()
        self.base.reset(np.random.default_rng(0))
        self.state = SwimState()
        self.gate = _Gate()
        self.prev = self.handoff = self.pending = self.mode = self.module = None
        self.w = self.reach = None
        self.base.aligned = False
        self.equip_attempt = False

    @torch.inference_mode()
    def act(self, p, v):
        assert type(p) == np.ndarray and p.shape == (64, 64, 3) and (p.dtype == np.uint8)
        assert type(v) == np.ndarray and v.shape == (67,) and (v.dtype == np.float32) and np.isfinite(v).all()
        v = _canonical_vector(v)
        t = round(float(v[11]) * 24000)
        if self.handoff is not None:
            return self.survive(v, p)
        x = self.state.features(p, v)
        features = self.land.sense(p, v)
        self.w = float(features[0][1, 3:8].mean())
        self.reach = features[3]
        active = self.gate.update(t, x, self.w)
        if v[50]:
            self.pending = self.pending or _danger(v, t, self.prev)
            self.prev = (t, float(v[9]) * 8)
            if t >= 6500:
                self.pending = self.pending or '6500'
            if v[22] > 0 and v[23] > 0:
                if not self.land.crafting or self.equip_attempt or v[35]:
                    self.pending = self.pending or 'both'
                elif not active:
                    self.equip_attempt = True
            low = round(float(v[3]) * 300) < 180 and (v[15] >= 0.125 or self.gate.stall >= 4)
            if active and (low or t - self.gate.start > 600):
                self.handoff = (t, 'low_air_stuck' if low else 'swim_timeout')
                self.gate.cancel(t)
                active = False
            elif not active and self.pending:
                self.handoff = (t, self.pending)
        if active:
            self.module = 'swim'
            self.mode = 'swim'
            a = self.gate.escape(t)
            if a is not None:
                self.mode = 'wall_turn' if a == 7 else 'wall_jump'
                return a
            logits, _ = _swim_predict(self.swimmer, p, x)
            return (2, 1, 4, 5, 6, 7, 10)[int(logits.argmax())]
        if self.handoff is None:
            if self.module == 'swim':
                crafting = self.land.crafting
                self.land.reset()
                self.land.crafting = crafting
            if v[50] and (not self.land.crafting):
                planks, sticks = np.rint(np.expm1(3 * v[19:21]))
                if planks >= 10 and sticks >= 4:
                    self.land.crafting = True
            self.module = 'land'
            a = self.land.act(p, v, features)
            self.mode = self.land.mode
            return a
        return self.survive(v, p)

    def survive(self, v, p):
        self.w = self.reach = None
        self.module = 'dual'
        self.base.aligned = False
        a = self.base.act(v, p)
        take = self.base.take
        self.mode = 'dual_skill' if take else 'dual'
        return a


class UnifiedV75Agent(MacroAgent):

    def __init__(self, model):
        self.model = model.eval()
        super().__init__(task='survive_day', pov_size=64, dig_pulses=1)

    def reset(self):
        super().reset()
        self.model.reset()

    def choose(self, observation, state):
        with torch.backends.mkldnn.flags(enabled=False):
            index = self.model.act(pov_array(observation, 64), vectorize(state, self.task_index))
        return MACROS[index]
