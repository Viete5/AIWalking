from collections import deque
from pathlib import Path

import numpy as np

from .storage import append, write


def support(points, full):
    pts = sorted(set(map(tuple, points)))
    if len(pts) < 2:
        return pts
    if not full:
        return [(pts[i][0], 0.0, pts[i][2]) for i in (0, -1)]

    def half(seq):
        chain = []
        for p in seq:
            while len(chain) >= 2:
                a, b = chain[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                chain.pop()
            chain.append(p)
        return chain

    return half(pts)[:-1] + half(pts[::-1])[:-1]


class Trace:
    def __init__(self):
        self.rows = deque(maxlen=1500)
        self.paths = [deque(maxlen=65), deque(maxlen=65)]
        self.last = [False, False]
        self.changed = [0, 0]
        self.durations = np.zeros((2, 2))
        self.load = np.zeros(2)
        self.double = self.length = 0

    def sample(self, e):
        p = e.p
        d = p.d
        self.load += e.contacts
        self.double += all(e.contacts)
        for i, b in enumerate(p.feet):
            self.paths[i].append(d.xpos[b].copy())
            if self.last[i] != e.contacts[i]:
                self.durations[i, int(self.last[i])] = (e.count - self.changed[i]) * e.dt
                self.changed[i] = e.count
                if e.contacts[i]:
                    axis = np.array([np.cos(e.angle), np.sin(e.angle)])
                    self.length = abs((d.xpos[b, :2] - d.xpos[p.feet[1 - i], :2]) @ axis)
        self.last = e.contacts.copy()
        row = dict(
            time=e.count * e.dt,
            speed=e.speed,
            target=e.target,
            distance=e.distance,
            mae=e.error / e.count,
            work=e.work,
            power=e.power,
            slip=e.slip,
            double=self.double / e.count,
            symmetry=1 - abs(self.load[0] - self.load[1]) / max(1, self.load.sum()),
            cadence=60 * e.steps / (e.count * e.dt),
            length=self.length,
            torque_norm=np.linalg.norm(d.actuator_force),
            left=int(e.contacts[0]),
            right=int(e.contacts[1]),
        )
        for i, axis in enumerate("xyz"):
            row["com_" + axis] = d.subtree_com[1, i]
            row["velocity_" + axis] = e.com_v[i]
        for i, name in enumerate(("left", "right")):
            row[name + "_stance"] = self.durations[i, 1]
            row[name + "_swing"] = self.durations[i, 0]
        for i, b in enumerate(p.feet):
            for j, axis in enumerate("xyz"):
                row[f"foot_{i}_{axis}"] = d.xpos[b, j]
        for i in range(p.m.nu):
            name = p.m.actuator(i).name
            row[name + "_q"] = d.qpos[p.q[i]]
            row[name + "_v"] = d.qvel[p.v[i]]
            row[name + "_tau"] = d.actuator_force[i]
            row[name + "_power"] = d.actuator_force[i] * d.actuator_velocity[i]
        self.rows.append(row)

    def export(self, folder: Path):
        write(folder / "trace.json", list(self.rows))
        for row in self.rows:
            append(folder / "trace.csv", row)
