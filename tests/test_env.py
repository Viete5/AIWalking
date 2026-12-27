import mujoco as mj
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3.common.env_checker import check_env as sb_check

from kinesis.env import Walker


@pytest.mark.parametrize("body", ["planar", "humanoid"])
def test_api(body):
    e = Walker(body)
    check_env(e, skip_render_check=True)
    sb_check(e)
    e.reset(seed=5)
    assert min(e.p.v) >= (6 if e.full else 3)
    for _ in range(500):
        o, r, end, t, _ = e.step(e.action_space.sample())
        assert np.isfinite(r) and e.observation_space.contains(o)
        assert e.p.d.xpos[1, 2] > 0.45
        if end or t:
            e.reset()
    e.reset()
    e.p.strength[:] = 0
    for _ in range(200):
        e.p.advance(e.prev)
    assert e.p.d.xpos[1, 2] < 0.6
    assert np.isfinite(e.p.d.qvel).all()
    mj.mj_forward(e.p.m, e.p.d)
    assert all(c.dist > -0.03 for c in e.p.d.contact)
