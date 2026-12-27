from dataclasses import dataclass

import numpy as np

from .analytics import Trace
from .env import Walker
from .storage import Actor


@dataclass
class Settings:
    surface: str = "flat"
    gravity: float = 9.81
    friction: float = 0.88
    mass: float = 1.0
    strength: float = 1.0
    target: float = 1.0
    angle: float = 0.0
    wind: float = 0.0
    pushes: bool = False
    failure: bool = False
    disabled: int = -1
    lateral: bool = False

    def apply(self, e):
        e.p.configure(
            mass=self.mass, gravity=self.gravity, friction=self.friction, strength=self.strength
        )
        if self.disabled >= 0:
            e.p.strength[self.disabled] = 0
        e.target = self.target
        e.angle = self.angle if e.full else 0
        e.impulse = 12 if self.pushes else 0


class Trial:
    def __init__(self, path=None, body="planar", seed=9521):
        self.path = path
        self.actor = Actor(path) if path else None
        self.seed = seed
        self.e = Walker(
            **dict(
                self.actor.c if path else {"body": body}, randomize=False, curriculum=False, stage=4
            )
        )
        self.falls = 0
        self.reset(Settings())

    def reset(self, s):
        self.e.reset(seed=self.seed, options={"surface": s.surface})
        s.apply(self.e)
        self.obs = self.e.observe()
        self.rng = np.random.default_rng(self.seed)
        self.trace = Trace()
        self.done = False

    def tick(self, s):
        e = self.e
        if self.done:
            return
        if s.wind:
            e.p.push([-s.wind, 0, 0], 2)
        if s.failure and e.count >= 100:
            e.p.strength[0] = 0
        if s.lateral and e.count == 100:
            e.p.push([0, 850, 0], 2)
        action = self.actor(self.obs) if self.actor else self.rng.uniform(-1, 1, e.p.m.nu)
        self.obs, _, end, t, _ = e.step(action)
        self.falls += int(end)
        self.done = end or t
        self.trace.sample(e)


def trials(paths):
    result = [Trial(p) for p in paths]
    if len({(t.e.body, t.e.control) for t in result}) != 1:
        raise ValueError("У моделей разные тела или тип управления")
    return result
