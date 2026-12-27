import math

import mujoco as mj
import numpy as np

from .analytics import support
from .session import Trial

G = mj.mjtGeom
V = mj.mjtVisFlag
MINT = (0.17, 1.0, 0.72, 1.0)
BLUE = (0.27, 0.63, 1.0, 1.0)
GOLD = (1.0, 0.59, 0.18, 1.0)
CAMERAS = ["Слежение", "Сбоку", "Спереди", "Сзади", "Сверху", "Орбита", "Штатив", "Свободная"]
MODES = ["Корпус", "Коллайдеры", "Скелет", "Нагрузка", "Силы", "Траектории"]
LAYERS = [
    "Центр масс",
    "Проекция",
    "Площадь опоры",
    "Контакты",
    "Силы",
    "Траектории",
    "Нагрузка",
    "Углы",
]


class View:
    def __init__(self, t: Trial):
        self.t = t
        self.scene = mj.MjvScene(t.e.p.m, maxgeom=1400)
        self.opt = mj.MjvOption()
        self.cam = mj.MjvCamera()
        self.cam.lookat[:] = [0.12, 0, 0.88]
        self.cam.distance = 3.45
        self.cam.azimuth = 118
        self.cam.elevation = -12
        self.drag = None
        self.force = np.zeros(3)

    def pick(self, x, y, aspect):
        p = self.t.e.p
        point = np.zeros(3)
        idx = [np.zeros(1, np.int32) for _ in range(3)]
        body = mj.mjv_select(p.m, p.d, self.opt, aspect, x, y, self.scene, point, *idx)
        if body > 0:
            local = p.d.xmat[body].reshape(3, 3).T @ (point - p.d.xpos[body])
            self.drag = (body, local, x, y)

    def pull(self, x, y, aspect):
        if self.drag:
            _, _, x0, y0 = self.drag
            cam = self.scene.camera[0]
            self.force = (
                np.cross(cam.forward, cam.up) * (x - x0) * aspect + cam.up * (y - y0)
            ) * 2400
            self.force *= min(1, 1200 / max(1, np.linalg.norm(self.force)))

    def anchor(self):
        b, local, *_ = self.drag
        d = self.t.e.p.d
        return d.xpos[b] + d.xmat[b].reshape(3, 3) @ local

    def apply(self):
        if self.drag:
            self.t.e.p.push(self.force.copy(), self.drag[0], self.anchor())

    def update(self, camera=0, mode=0, grid=True, layers=(), focus=None):
        e = self.t.e
        p = e.p
        m, d = p.m, p.d
        cam = self.cam
        if camera < 6:
            target = d.xpos[1] if focus is None else focus
            cam.lookat[:2] += 0.18 * (target[:2] - cam.lookat[:2])
            cam.azimuth = [118, 90, 180, 0, 90, 100 + d.time * 19][camera]
            cam.elevation = [-12, -6, -10, -10, -89, -13][camera]
        o = self.opt
        o.geomgroup[:3] = [mode == 1, mode not in (1, 2), 1]
        o.flags[V.mjVIS_CONTACTPOINT] = 3 in layers
        o.flags[V.mjVIS_CONTACTFORCE] = mode == 4 or 4 in layers
        mj.mjv_updateScene(m, d, o, None, cam, mj.mjtCatBit.mjCAT_ALL, self.scene)
        self.decorate(self.scene, mode, grid, layers)

    def decorate(self, scene, mode, grid, layers):
        p = self.t.e.p
        d, m = p.d, p.m

        def add(a, b=None, color=MINT, width=0.01, kind=G.mjGEOM_CAPSULE):
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            mj.mjv_initGeom(
                g,
                G.mjGEOM_SPHERE,
                np.full(3, width),
                np.array(a, dtype=float),
                np.eye(3).ravel(),
                np.array(color, np.float32),
            )
            if b is not None:
                mj.mjv_connector(g, kind, width, np.asarray(a, float), np.asarray(b, float))
            g.emission = 0.5
            g.category = mj.mjtCatBit.mjCAT_DECOR

        if grid:
            x = int(d.xpos[1, 0])
            for i in range(-14, 15):
                shade = (0.25, 0.36, 0.45, 0.44 if i % 2 == 0 else 0.18)
                t = x + i * 0.5
                h = p.slope * t + 0.002
                add([t, -7, h], [t, 7, h], shade, 1, G.mjGEOM_LINE)
                add(
                    [x - 7, i * 0.5, p.slope * (x - 7) + 0.002],
                    [x + 7, i * 0.5, p.slope * (x + 7) + 0.002],
                    shade,
                    1,
                    G.mjGEOM_LINE,
                )
                if i % 2 == 0:
                    add([t, -0.7, h], [t, -0.59, h], (0.25, 0.68, 0.66, 0.8), 0.006)
        if mode == 3 or 6 in layers:
            for i, b in enumerate(m.jnt_bodyid[m.actuator_trnid[:, 0]]):
                load = abs(d.actuator_force[i]) / p.limit[i]
                add(d.xpos[b], color=(load, 1 - load, 0.32, 0.88), width=0.092)
        if mode == 2:
            for b in range(1, m.nbody):
                a = d.xpos[b]
                add(a, color=BLUE, width=0.044)
                if b > 1:
                    add(a, d.xpos[m.body_parentid[b]], width=0.018)
                add(a, d.xipos[b], color=BLUE, width=0.016)
            add(d.xpos[2], d.xpos[2] + d.xmat[2].reshape(3, 3)[:, 2] * 0.55, width=0.02)
        if 7 in layers:
            for j in m.actuator_trnid[:, 0]:
                u = d.xaxis[j]
                a = np.cross(u, [0, 0, 1] if abs(u[2]) < 0.9 else [1, 0, 0])
                a /= np.linalg.norm(a)
                b = np.cross(u, a)
                start = d.xanchor[j] + 0.105 * u
                pts = [
                    start + 0.115 * (a * math.cos(v) + b * math.sin(v))
                    for v in np.linspace(0, d.qpos[m.jnt_qposadr[j]], 9)
                ]
                for v, w in zip(pts, pts[1:], strict=False):
                    add(v, w, GOLD, 0.006)
        com = d.subtree_com[1]
        floor = [*com[:2], p.height(com[0]) + 0.016]
        if 0 in layers:
            add(com, color=GOLD, width=0.049)
            # Surface marker along the viewing direction for an opaque shell.
            add(com - 0.21 * scene.camera[0].forward, color=GOLD, width=0.032)
        if 1 in layers:
            add(com, floor, GOLD, 0.008)
            add(floor, color=GOLD, width=0.028)
        if 2 in layers:
            pts = support(
                [
                    c.pos.copy() + [0, 0, 0.017]
                    for c in d.contact
                    if 0 in m.geom_bodyid[c.geom]
                    and any(b in p.feet for b in m.geom_bodyid[c.geom])
                ],
                self.t.e.full,
            )
            for i, a in enumerate(pts):
                add(a, width=0.022)
                if len(pts) > 1:
                    add(a, pts[i - 1])
        if mode == 5 or 5 in layers:
            for path, color in zip(self.t.trace.paths, (MINT, BLUE), strict=False):
                points = list(path)[::2]
                for a, b in zip(points, points[1:], strict=False):
                    add(a, b, color, 0.008)
        if self.drag:
            point = self.anchor()
            add(point, point + self.force * 0.0008, GOLD, 0.025, G.mjGEOM_ARROW)
