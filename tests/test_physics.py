import mujoco as mj
import numpy as np
import pytest

from kinesis.analytics import support
from kinesis.env import Walker
from kinesis.physics import SURFACES, Plant
from kinesis.scene import View
from kinesis.session import Settings, Trial


@pytest.mark.parametrize("kind", ["planar", "humanoid"])
def test_torque_and_pd(kind):
    p = Plant(kind, "torque")
    np.testing.assert_equal(p.targets(np.full(p.m.nu, -4.0)), -p.limit)
    p.advance(np.ones(p.m.nu))
    np.testing.assert_allclose(p.d.actuator_force, p.limit)
    p = Plant(kind, "pd")
    m, d = p.m, p.d
    d.ctrl[:] = p.targets(np.ones(m.nu))
    d.qvel[p.v] = 0.7
    mj.mj_forward(m, d)
    expected = (
        m.actuator_gainprm[:, 0] * (d.ctrl - d.qpos[p.q]) + m.actuator_biasprm[:, 2] * d.qvel[p.v]
    )
    np.testing.assert_allclose(d.actuator_force, np.clip(expected, -p.limit, p.limit))
    p.strength[0] = 0
    p.advance(np.ones(m.nu))
    assert d.actuator_force[0] == 0


@pytest.mark.parametrize("terrain", SURFACES)
def test_surface(terrain):
    e = Walker(randomize=True)
    a, _ = e.reset(seed=50, options={"surface": terrain})
    assert e.p.d.ncon == 0
    b, _ = e.reset(seed=50, options={"surface": terrain})
    np.testing.assert_array_equal(a, b)
    if terrain != "flat":
        assert any(e.p.height(x) != 0 for x in range(1, 5))


def test_mass_and_forces():
    a, b = Walker(), Walker()
    a.reset(seed=4)
    b.reset(seed=4)
    p = a.p
    pose = p.d.qpos.copy()
    p.configure(mass=1.2, gravity=4, friction=0.2)
    np.testing.assert_allclose(p.d.qpos, pose)
    np.testing.assert_allclose(p.m.body_inertia, 1.2 * b.p.m.body_inertia)
    assert p.m.geom_friction[0, 0] == 0.2
    assert b.p.m.opt.gravity[2] == -9.81
    p.configure()
    p.push([100, 0, 0], 2, p.d.xipos[2] + [0, 0, 0.2])
    np.testing.assert_allclose(p.d.xfrc_applied[2], [100, 0, 0, 0, 20, 0])
    np.testing.assert_allclose(p.d.qpos, pose)
    a.step(a.prev)
    b.step(b.prev)
    assert a.speed > b.speed and not p.d.xfrc_applied.any()


def test_contact_hull():
    assert not support([], True)
    p = (0, 0, 0)
    assert support([p, p], True) == [p]
    assert len(support([p, (1, 1, 1), (2, 2, 2)], True)) == 2
    points = [p, (1, 0, 0.1), (1, 1, 0.1), (0, 1, 0), (0.5, 0.4, 0.05)]
    assert len(support(points, True)) == 4
    assert support(points, False) == [p, (1.0, 0.0, 0.1)]


def test_com_work_and_export(tmp_path):
    trial = Trial()
    e = trial.e
    d, m = e.p.d, e.p.m
    for _ in range(12):
        trial.tick(Settings())
        np.testing.assert_allclose(
            d.subtree_com[1], np.average(d.xipos, axis=0, weights=m.body_mass), atol=1e-12
        )
    assert e.work == pytest.approx(sum(row["power"] * 0.02 for row in trial.trace.rows))
    assert e.power == pytest.approx(sum(abs(d.actuator_force * d.actuator_velocity)))
    trial.trace.export(tmp_path)
    assert len((tmp_path / "trace.csv").read_text().splitlines()) == 13
    assert "cadence" in (tmp_path / "trace.json").read_text()


def test_ray_and_layers():
    trial = Trial()
    v = View(trial)
    for mode in range(6):
        v.update(mode=mode, layers=range(8))
        assert v.scene.ngeom > 50
    v.pick(0.45, 0.5, 1.0)
    assert v.drag
    v.pull(0.8, 0.3, 1.0)
    v.apply()
    assert 0 < np.linalg.norm(v.force) <= 1200
    assert np.linalg.norm(trial.e.p.d.xfrc_applied) > 0


def test_time_limit_and_nan():
    e = Walker(horizon=1)
    e.reset(seed=20)
    _, r, end, t, info = e.step(e.prev)
    assert not end and t
    assert r == pytest.approx(sum(info["terms"].values()))
    assert info["terms"]["energy"] <= 0 and info["terms"]["velocity"] >= 0
    with pytest.raises(ValueError):
        e.step(e.prev * np.nan)
