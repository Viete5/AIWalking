import copy
import xml.etree.ElementTree as ET
from functools import lru_cache

import mujoco as mj
import numpy as np

from .config import ROOT

SURFACES = ["flat", "up", "down", "steps", "rough", "obstacles"]


@lru_cache(maxsize=12)
def template(body: str, surface: str):
    if body not in ("planar", "humanoid") or surface not in SURFACES:
        raise ValueError("Неизвестная модель или поверхность")
    tree = ET.parse(ROOT / "assets/models" / f"{body}.xml")
    slope = {"up": 0.065, "down": -0.065}.get(surface, 0)
    tree.find(".//geom[@name='ground']").set("euler", f"0 {-slope} 0")
    heights = np.zeros(12)
    if surface in SURFACES[3:]:
        heights = {
            "steps": np.array([1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1]) * 0.024,
            "rough": np.random.default_rng(77).uniform(0.005, 0.046, 12),
            "obstacles": np.array([0, 1, 0, 0] * 3) * 0.07,
        }[surface]
        for i, h in enumerate(heights):
            tree.find(f".//geom[@name='block{i}']").set("pos", f"{1 + i * 0.32} 0 {h - 0.06}")
    return (
        mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode")),
        np.tan(slope),
        heights,
    )


class Plant:
    def __init__(self, body: str, control: str, surface="flat"):
        self.base, self.slope, self.heights = template(body, surface)
        m = self.m = copy.copy(self.base)
        self.d = mj.MjData(m)
        self.surface = surface
        self.torque = control == "torque"
        if self.torque:
            m.actuator_gainprm[:, 0] = 1
            m.actuator_biasprm[:] = 0
        self.limit = self.base.actuator_forcerange[:, 1]
        ids = m.actuator_trnid[:, 0]
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.bounds = m.jnt_range[ids].T
        self.neutral = np.zeros(m.nu)
        self.span = np.minimum(0.64, (self.bounds[1] - self.bounds[0]) / 2)
        for i in range(m.nu):
            name = m.actuator(i).name
            if "knee" in name:
                self.neutral[i] = 0.22
                self.span[i] = 1.05
            elif "hip" in name or "ankle" in name:
                self.neutral[i] = -0.11
            elif "elbow" in name:
                self.neutral[i] = -0.32
        self.feet = [m.body(s + "_foot").id for s in ("left", "right")]
        self.strength = np.ones(m.nu)

    def height(self, x):
        j = int((x - 0.84) // 0.32)
        return self.slope * x + (self.heights[j] if 0 <= j < 12 else 0)

    def configure(self, mass=1.0, gravity=9.81, friction=0.88, strength=1.0, damping=1.0):
        m, b = self.m, self.base
        m.body_mass[:] = b.body_mass * mass
        m.body_inertia[:] = b.body_inertia * np.asarray(mass).reshape(-1, 1)
        m.opt.gravity[2] = -gravity
        m.geom_friction[m.geom_bodyid == 0, 0] = friction
        m.dof_damping[:] = b.dof_damping * damping
        self.strength[:] = strength
        q = self.d.qpos.copy()
        v = self.d.qvel.copy()
        t = self.d.time
        mj.mj_setConst(m, self.d)
        self.d.qpos[:] = q
        self.d.qvel[:] = v
        self.d.time = t
        mj.mj_forward(m, self.d)

    def targets(self, action):
        a = np.clip(action, -1, 1)
        return (
            a * self.limit * self.strength
            if self.torque
            else np.clip(self.neutral + a * self.span, *self.bounds)
        )

    def advance(self, action):
        self.m.actuator_forcerange[:] = self.base.actuator_forcerange * self.strength[:, None]
        self.d.ctrl[:] = self.targets(action)
        mj.mj_step(self.m, self.d, nstep=5)
        self.d.xfrc_applied[:] = 0

    def push(self, force, body=1, point=None):
        f = np.asarray(force, dtype=float)
        f *= min(1, 1500 / max(1, np.linalg.norm(f)))
        self.d.xfrc_applied[body, :3] += f
        if point is not None:
            self.d.xfrc_applied[body, 3:] += np.cross(point - self.d.xipos[body], f)
