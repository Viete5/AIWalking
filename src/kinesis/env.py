import math
from functools import lru_cache

import gymnasium as gym
import mujoco as mj
import numpy as np

from .config import read
from .physics import SURFACES, Plant
from .reward import compose, weights

task_config = lru_cache(None)(read)


class Walker(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    dt = 0.02

    def __init__(
        self,
        body="planar",
        control="pd",
        stage=4,
        smooth=0.15,
        reward="full",
        randomize=False,
        curriculum=False,
        render_mode=None,
        task=None,
        horizon=600,
        **kwargs,
    ):
        self.body, self.control = body, control
        self.full = body == "humanoid"
        self.p = Plant(body, control)
        self.stage, self.smooth, self.randomize, self.replay = stage, smooth, randomize, curriculum
        self.task = task or task_config("task")
        self.w = weights(self.task, reward)
        self.render_mode = render_mode
        self.renderer = None
        self.horizon = horizon
        n = self.p.m.nu
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-100.0, 100.0, (24 + 3 * n,), np.float32)

    def set_stage(self, value: int):
        self.stage = value

    def rng_state(self, state=None):
        if state is not None:
            self.np_random.bit_generator.state = state
        return self.np_random.bit_generator.state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        opt = options or {}
        self.level = self.stage
        if self.replay and self.stage > 1 and rng.random() < self.task["replay"]:
            self.level = int(rng.integers(1, self.stage))
        _, lo, hi, self.impulse, *_ = self.task["stages"][self.level - 1]
        self.target = opt.get("target", rng.uniform(lo, hi))
        self.angle = (
            opt.get("angle", rng.uniform(-0.45, 0.45) if self.full and self.level >= 5 else 0.0)
            if self.full
            else 0.0
        )
        surface = opt.get("surface") or (rng.choice(SURFACES) if self.level == 7 else "flat")
        if self.p.surface != surface:
            self.p = Plant(self.body, self.control, surface)
        p = self.p
        m, d = p.m, p.d
        self.delay = self.noise = 0
        if self.randomize or (self.level >= 6 and self.replay):
            r = self.task["random"]
            self.noise = rng.uniform(*r["noise"])
            self.delay = rng.integers(r["delay"][0], r["delay"][1] + 1)
            self.impulse = max(self.impulse, rng.uniform(*r["impulse"]))
            p.configure(
                mass=rng.uniform(*r["mass"], m.nbody),
                strength=rng.uniform(*r["strength"], m.nu),
                **{k: rng.uniform(*r[k]) for k in ("friction", "gravity", "damping")},
            )
        else:
            p.configure()
        mj.mj_resetData(m, d)
        a = self.task["initial"]["angle"]
        v = self.task["initial"]["velocity"]
        d.qpos[p.q] = np.clip(0.45 * p.neutral + rng.uniform(-a, a, m.nu), *p.bounds)
        if self.full:
            d.qpos[4:7] = rng.uniform(-a / 2, a / 2, 3)
            mj.mj_normalizeQuat(m, d.qpos)
        else:
            d.qpos[2] = rng.uniform(-a, a)
        d.qvel[:] = rng.uniform(-v, v, m.nv)
        mj.mj_forward(m, d)
        # Exact lowest corner height for each oriented foot box.
        gap = 1.0
        for b in p.feet:
            g = m.body_geomadr[b]
            normal = np.array([-p.slope, 0, 1.0])
            gap = min(
                gap,
                normal @ d.geom_xpos[g]
                - abs(normal @ d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g],
            )
        d.qpos[2 if self.full else 1] += 0.001 - gap
        mj.mj_forward(m, d)
        self.prev = np.zeros(m.nu)
        self.queue = [self.prev] * self.delay
        self.count = self.distance = self.work = self.error = self.steps = self.bias = 0
        self.contacts = [False, False]
        self.last = -1
        self.slip = self.power = self.speed = 0.0
        self.start = d.subtree_com[1].copy()
        self.last_com = self.start
        self.com_v = np.zeros(3)
        return self.observe(), {}

    def observe(self):
        p = self.p
        d = p.d
        rot = d.xmat[2].reshape(3, 3)
        x = d.xpos[1, 0]
        self.height = d.xpos[1, 2] - p.height(x)
        obs = np.concatenate(
            (
                [self.height],
                rot[:, 0],
                -rot[2],
                self.com_v,
                d.cvel[2, :3],
                d.qpos[p.q],
                d.qvel[p.v],
                self.contacts,
                [sum(self.contacts)],
                self.prev,
                [self.target, math.cos(self.angle), math.sin(self.angle)],
                [p.height(x + t) - p.height(x) for t in (0.15, 0.35, 0.55, 0.8, 1.1)],
            )
        )
        if self.noise:
            obs += self.np_random.normal(0, self.noise, len(obs))
        return np.clip(obs, -100, 100).astype(np.float32)

    def disturb(self, impulse):
        angle = (
            self.np_random.uniform(-math.pi, math.pi)
            if self.full
            else self.np_random.choice([0, math.pi])
        )
        self.p.push(
            [impulse * math.cos(angle) / self.dt, impulse * math.sin(angle) / self.dt, 0], 2
        )

    def step(self, action):
        p = self.p
        m, d = p.m, p.d
        a = np.clip(action, -1, 1) * (1 - self.smooth) + self.prev * self.smooth
        if not np.isfinite(a).all():
            raise ValueError("Некорректное действие")
        if self.impulse and self.count % 125 == 80:
            self.disturb(self.np_random.uniform(0.5, 1) * self.impulse)
        self.queue.append(a)
        p.advance(self.queue.pop(0))
        self.count += 1
        if (
            not np.isfinite(d.qpos).all()
            or not np.isfinite(d.qvel).all()
            or d.time < self.count * self.dt - 0.001
        ):
            return (
                np.zeros(self.observation_space.shape, np.float32),
                -2.0,
                True,
                False,
                {"invalid": True},
            )
        self.com_v = (d.subtree_com[1] - self.last_com) / self.dt
        self.last_com = d.subtree_com[1].copy()
        c, s = math.cos(self.angle), math.sin(self.angle)
        self.speed = v = self.com_v[0] * c + self.com_v[1] * s
        self.distance += v * self.dt
        self.error += abs(v - self.target)
        touching = [False, False]
        slip = impact = 0.0
        low = knee = False
        for contact in d.contact:
            b1, b2 = m.geom_bodyid[contact.geom]
            if b1 and b2:
                continue
            b = b1 + b2
            if b in p.feet:
                idx = p.feet.index(b)
                touching[idx] = True
                vel = d.cvel[b]
                r = contact.pos - d.subtree_com[1]
                dx = vel[3] + vel[1] * r[2] - vel[2] * r[1]
                dy = vel[4] + vel[2] * r[0] - vel[0] * r[2]
                slip = max(slip, math.hypot(dx, dy))
                impact = max(impact, -vel[5])
            else:
                low |= b <= 2
                knee = True
        left, right = p.feet
        split = (d.xpos[left, 0] - d.xpos[right, 0]) * c + (d.xpos[left, 1] - d.xpos[right, 1]) * s
        self.bias = 0.96 * self.bias + 0.04 * split
        transfer = False
        for i in range(2):
            if (
                touching[i]
                and not self.contacts[i]
                and i != self.last
                and split * (1 - 2 * i) > 0.13
            ):
                self.steps += int(self.last != -1)
                self.last = i
                transfer = True
        self.contacts = touching
        self.slip = slip
        self.power = abs(d.actuator_force * d.actuator_velocity).sum()
        self.work += self.power * self.dt
        rate = np.square(a - self.prev).sum()
        self.prev = a
        obs = self.observe()
        up = d.xmat[2, 8]
        fall = bool(
            low
            or self.height < 0.63
            or up < 0.56
            or abs(d.xpos[1, 1]) > 20
            or abs(d.xpos[1, 0]) > 50
        )
        q = d.qpos[p.q]
        terms = compose(
            self.w,
            self.dt,
            speed=v,
            target=self.target,
            up=up,
            height=self.height,
            heading=d.xmat[2, 0] * c + d.xmat[2, 3] * s,
            transfer=transfer * min(1.0, abs(split) / 0.52),
            asymmetry=abs(self.bias),
            power=self.power,
            rate=rate,
            slip=slip,
            impact=impact,
            limit=np.count_nonzero((q < p.bounds[0]) | (q > p.bounds[1])),
            lateral=self.com_v[1] * c - self.com_v[0] * s,
            flight=not any(touching),
            knee=knee,
            fall=fall,
        )
        if self.level >= 5 and self.count % 150 == 0:
            self.target = (
                0.0
                if self.count == 300
                else self.np_random.uniform(*self.task["stages"][self.level - 1][1:3])
            )
            obs = self.observe()
        return (
            obs,
            sum(terms.values()),
            fall,
            self.count >= self.horizon and not fall,
            {
                "terms": terms,
                "speed": float(v),
                "work": float(self.work),
                "error": float(self.error / self.count),
                "fall": fall,
                "up": float(up),
            },
        )

    def render(self):
        if self.render_mode == "rgb_array":
            if self.renderer is None or self.renderer.model is not self.p.m:
                self.close()
                self.renderer = mj.Renderer(self.p.m, 360, 640)
            cam = mj.MjvCamera()
            cam.lookat[:] = [self.p.d.xpos[1, 0], 0, 0.87]
            cam.distance = 3.3
            cam.azimuth = 100
            self.renderer.update_scene(self.p.d, cam)
            return self.renderer.render()

    def close(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None
