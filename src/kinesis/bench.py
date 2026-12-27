import importlib.metadata
import json
import platform
import shutil
import time

import mujoco as mj
import numpy as np
import psutil
import torch

from .config import config
from .env import Walker


def devices():
    names = ["cpu"]
    if torch.backends.mps.is_available():
        names.append("mps")
    if torch.cuda.is_available():
        names.append("cuda")
    return names


def doctor():
    import glfw

    info = dict(
        system=platform.platform(),
        cpu=psutil.cpu_count(),
        devices=devices(),
        ffmpeg=shutil.which("ffmpeg"),
        versions={
            k: importlib.metadata.version(k)
            for k in ["mujoco", "torch", "stable-baselines3", "gymnasium", "imgui-bundle", "glfw"]
        },
    )
    info["display"] = False
    if glfw.init():
        glfw.window_hint(glfw.VISIBLE, 0)
        w = glfw.create_window(100, 100, "GL", None, None)
        if w:
            from OpenGL import GL

            glfw.make_context_current(w)
            info["display"] = GL.glGetString(GL.GL_VERSION).decode()
        glfw.terminate()
    return info


def benchmark(steps=2048, render=False):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    from .training import vector

    torch.set_num_threads(1)
    results = doctor()
    e = Walker(render_mode="rgb_array" if render else None)
    e.reset(seed=19)
    start = time.monotonic()
    mj.mj_step(e.p.m, e.p.d, 5000)
    results["physics_hz"] = round(5000 / (time.monotonic() - start))
    e.reset(seed=19)
    start = time.monotonic()
    a = np.zeros(6)
    for _ in range(1500):
        _, _, end, t, _ = e.step(a)
        if end or t:
            e.reset()
    results["control_hz"] = round(1500 / (time.monotonic() - start))
    if render:
        e.render()
        start = time.monotonic()
        for _ in range(60):
            e.render()
        results["offscreen_fps"] = round(60 / (time.monotonic() - start))
    e.close()
    results["ppo"] = []
    for device in devices():
        for n in [1, 4, 8]:
            vec = VecNormalize(vector(config(envs=n)), norm_reward=False)
            try:
                model = PPO(
                    "MlpPolicy",
                    vec,
                    device=device,
                    seed=12,
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.05),
                    n_steps=256,
                    n_epochs=5,
                    batch_size=256,
                )
                start = time.monotonic()
                model.learn(steps)
                rate = round(model.num_timesteps / (time.monotonic() - start))
                row = dict(
                    device=device,
                    envs=n,
                    fps=rate,
                    eta_1M_s=round(1e6 / rate),
                    rss_mb=round(psutil.Process().memory_info().rss / 1e6),
                )
            except (RuntimeError, NotImplementedError) as err:
                row = dict(device=device, envs=n, error=str(err)[:180])
            finally:
                vec.close()
            results["ppo"].append(row)
    print(json.dumps(results, indent=2))
    return results
