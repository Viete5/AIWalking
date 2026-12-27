import json
import os
import subprocess
import sys

import numpy as np
import pytest

from kinesis.config import ROOT, config, read
from kinesis.evaluation import evaluate, mean, passed
from kinesis.experiment import summarize
from kinesis.session import Settings, trials
from kinesis.storage import Actor
from kinesis.training import load_config, restore, train, vector


def test_config_and_curriculum():
    assert config("humanoid")["layers"] == [256, 256]
    assert config(envs=0)["envs"] > 0
    with pytest.raises(ValueError):
        config(ppo={"batch_size": 127})
    task = read("task")
    stats = dict(duration=12, fall=0, error=0.1, distance=11, up=1.0, success=1.0)
    assert passed(task, 4, stats)
    assert not passed(task, 4, dict(stats, distance=0))
    assert not passed(task, 4, dict(stats, success=0.5))
    assert summarize([1, 2])["half_ci95"] is None
    assert summarize([1, 2, 3])["sd"] == 1


def test_ppo_resume(tmp_path):
    cfg = config("smoke-test", steps=512, norm_reward=True)
    run = train(cfg, run=tmp_path / "new")
    path = run / "step-512.zip"
    c = load_config(path)
    assert c["seed"] == cfg["seed"]
    actor = Actor(path)
    model, vec = restore(path, vector(c), c, run)
    try:
        frozen = vec.obs_rms.mean.copy()
        obs = np.linspace(-0.2, 0.2, 42).astype(np.float32)
        np.testing.assert_allclose(
            actor(obs), model.predict(vec.normalize_obs(obs), deterministic=True)[0], atol=2e-6
        )
        assert vec.ret_rms.count > 512
        assert model.policy.optimizer.state
        assert len(evaluate(actor, 2)) == 2
        np.testing.assert_array_equal(frozen, vec.obs_rms.mean)
    finally:
        vec.close()
    r = train(dict(c, steps=256), path, tmp_path / "resume")
    assert Actor(r / "latest.npz").steps == 768
    assert json.loads((r / "progress.json").read_text())["updates"] > 2


def test_parallel_cli(tmp_path):
    run = tmp_path / "parallel"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kinesis",
            "train",
            "--preset",
            "smoke-test",
            "--backend",
            "subproc",
            "--steps",
            "256",
            "--run",
            str(run),
        ],
        check=True,
        timeout=120,
    )
    assert Actor(run / "latest.npz").steps == 256


def test_demo_motion():
    path = ROOT / "assets/policies/walker.npz"
    a, b = trials([path, path])
    for _ in range(130):
        for trial in (a, b):
            trial.tick(Settings())
    np.testing.assert_array_equal(a.obs, b.obs)
    assert a.e.steps > 1
    stats = mean(evaluate(a.actor, 3, 83000))
    assert passed(a.actor.c["task"], 4, stats)
    with pytest.raises(ValueError):
        trials([path, ROOT / "assets/policies/balance-3d.npz"])


@pytest.mark.skipif(
    sys.platform.startswith("linux") and not os.getenv("DISPLAY"), reason="Требуется дисплей GLFW"
)
def test_gl(tmp_path):
    from kinesis.app import run
    from kinesis.env import Walker

    e = Walker(render_mode="rgb_array")
    e.reset()
    assert e.render().std() > 5
    e.close()
    path = tmp_path / "ui.png"
    run(frames=4, capture=path, size=(1100, 680))
    assert path.stat().st_size > 10000


def test_graph_and_raw_evaluation(tmp_path):
    import csv

    from kinesis import gallery

    with (ROOT / "docs/results/stride.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert int(rows[0]["timesteps"]) == 0 and int(rows[-1]["timesteps"]) == 1001472
    measured = mean(evaluate(Actor(ROOT / "assets/policies/walker.npz"), 6))
    assert measured["distance"] == pytest.approx(float(rows[-1]["distance"]), abs=0.05)
    assert gallery.ASSETS.joinpath("plots/evaluation.png").stat().st_size > 10000
