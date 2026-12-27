import hashlib
import importlib.metadata
import io
import json
import logging
import pickle
import random
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecCheckNan, VecNormalize

from .config import ROOT, RUNS, config, read
from .env import Walker
from .evaluation import evaluate, mean, passed
from .storage import Actor, append, atomic, snapshot, write


def make(c):
    return Monitor(Walker(**c))


def vector(c):
    factories = [partial(make, c) for _ in range(c["envs"])]
    base = (
        SubprocVecEnv(factories, start_method="spawn")
        if c["backend"] == "subproc"
        else DummyVecEnv(factories)
    )
    return VecCheckNan(base, raise_exception=True)


def load_config(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("config.json"))


def save(path, model, vec, c, actor):
    rng = [
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        vec.env_method("rng_state"),
    ]
    if model.device.type == "cuda":
        rng.append(torch.cuda.get_rng_state())
    if model.device.type == "mps":
        rng.append(torch.mps.get_rng_state())
    with atomic(path) as stream, zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as z:
        buf = io.BytesIO()
        model.save(buf)
        z.writestr("ppo.zip", buf.getvalue())
        z.writestr("normalization.pkl", pickle.dumps(vec))
        z.writestr("rng.pkl", pickle.dumps(rng))
        z.writestr("config.json", json.dumps(c))
        z.write(actor, "actor.npz")


def restore(path, base, c, run):
    with zipfile.ZipFile(path) as z:
        vec = pickle.loads(z.read("normalization.pkl"))
        vec.set_venv(base)
        model = PPO.load(
            io.BytesIO(z.read("ppo.zip")),
            env=vec,
            device=c["device"],
            tensorboard_log=str(run / "tensorboard"),
            learning_rate=c["ppo"]["learning_rate"],
        )
        py, npstate, cpu, workers, *gpu = pickle.loads(z.read("rng.pkl"))
        random.setstate(py)
        np.random.set_state(npstate)
        torch.set_rng_state(cpu)
        # PPO.load schedules a reset seed on the concrete VecEnv, behind both wrappers.
        vec.unwrapped._reset_seeds()
        for i, state in enumerate(workers):
            vec.env_method("rng_state", state, indices=i)
        if gpu and model.device.type in ("mps", "cuda"):
            getattr(torch, model.device.type).set_rng_state(gpu[0])
    return model, vec


class Reports(BaseCallback):
    def __init__(self, run, c, vec):
        super().__init__()
        self.run, self.c, self.vec = run, c, vec
        self.best = {}
        self.sums = defaultdict(float)
        self.started = time.monotonic()
        self.last = None
        self.outcomes = []

    def _on_rollout_start(self):
        self.report(False)

    def _on_training_end(self):
        self.report(True)

    def _on_step(self):
        for info in self.locals["infos"]:
            if info.get("invalid"):
                raise ArithmeticError("Нестабильная физика")
            for key, val in info["terms"].items():
                self.sums["component_" + key] += val
            if "episode" in info:
                self.outcomes.append(float(info["fall"]))
                self.outcomes = self.outcomes[-100:]
            for key in ("speed", "error", "work"):
                self.sums[key] += info[key]
        return True

    def report(self, final):
        n = self.model.num_timesteps
        c = self.c
        run = self.run
        if n == self.last:
            return
        first = self.last is None
        if first:
            self.start = n

        def due(k):
            return final or first or n // c[k] > self.last // c[k]

        actor = run / "latest.npz"
        snapshot(actor, self.model, self.vec, c)
        if not first:
            elapsed = time.monotonic() - self.started
            row = dict(
                steps=n,
                seconds=round(elapsed, 2),
                fps=round((n - self.start) / elapsed),
                stage=c["stage"],
                updates=self.model._n_updates,
                **{k: v / (n - self.last) for k, v in self.sums.items()},
            )
            for k in (
                "loss",
                "approx_kl",
                "entropy_loss",
                "explained_variance",
                "value_loss",
                "policy_gradient_loss",
            ):
                value = float(self.logger.name_to_value.get("train/" + k, 0))
                if not np.isfinite(value) and k != "explained_variance":
                    raise ArithmeticError(k)
                row[k] = value if np.isfinite(value) else None
            row["fall"] = float(np.mean(self.outcomes)) if self.outcomes else None
            episodes = self.model.ep_info_buffer
            for k, key in [("r", "reward"), ("l", "length")]:
                row[key] = float(np.mean([e[k] for e in episodes])) if episodes else None
            for k, v in row.items():
                if v is not None:
                    self.logger.record("lab/" + k, v)
            append(run / "metrics.csv", row)
            write(run / "progress.json", row)
            self.sums.clear()
        if due("save") or (run / "save").exists():
            save(run / f"step-{n}.zip", self.model, self.vec, c, actor)
            (run / "save").unlink(missing_ok=True)
        if due("evaluate"):
            stage = c["stage"]
            rows = evaluate(Actor(actor), c["episodes"])
            stats = mean(rows)
            write(run / "evaluations" / f"{n}.json", rows)
            append(run / "evaluation.csv", dict(timesteps=n, stage=stage, **stats))
            logging.info(
                "PPO %d stage=%d duration=%.2f distance=%.2f success=%.2f error=%.2f",
                n,
                stage,
                stats["duration"],
                stats["distance"],
                stats["success"],
                stats["error"],
            )
            if stats["reward"] > self.best.get(stage, -np.inf):
                self.best[stage] = stats["reward"]
                save(run / f"best-{stage}.zip", self.model, self.vec, c, actor)
            if c["curriculum"] and stage < 7 and passed(c["task"], stage, stats):
                save(run / f"stage-{stage}.zip", self.model, self.vec, c, actor)
                c["stage"] += 1
                self.vec.env_method("set_stage", c["stage"])
        self.last = n
        if not final:
            while (run / "pause").exists() and not (run / "stop").exists():
                if (run / "save").exists():
                    save(run / f"step-{n}.zip", self.model, self.vec, c, actor)
                    (run / "save").unlink(missing_ok=True)
                time.sleep(0.15)
            if (run / "stop").exists():
                save(run / f"step-{n}.zip", self.model, self.vec, c, actor)
                raise StopIteration


def train(c: dict, resume=None, run=None):
    torch.set_num_threads(1)
    c = config(**c)
    c.setdefault("task", read("task"))
    if c["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна, попробуйте --device cpu")
    if c["device"] == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS недоступен, попробуйте --device cpu")
    run = Path(run or RUNS / (c["body"] + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    run.mkdir(parents=True)
    print(run, flush=True)
    c["xml"] = hashlib.sha256(
        (ROOT / "assets/models" / f"{c['body']}.xml").read_bytes()
    ).hexdigest()
    if resume and load_config(resume)["xml"] != c["xml"]:
        raise ValueError("MJCF изменён")
    (run / "config.yaml").write_text(yaml.safe_dump(c))
    base = vector(c)
    try:
        if resume:
            model, vec = restore(resume, base, c, run)
        else:
            vec = VecNormalize(base, norm_reward=c["norm_reward"], gamma=c["ppo"]["gamma"])
            model = PPO(
                "MlpPolicy",
                vec,
                device=c["device"],
                seed=c["seed"],
                tensorboard_log=str(run / "tensorboard"),
                policy_kwargs=dict(net_arch=c["layers"], log_std_init=c["log_std"]),
                **c["ppo"],
            )
        versions = {
            k: importlib.metadata.version(k)
            for k in ("numpy", "mujoco", "torch", "gymnasium", "stable-baselines3")
        }
        write(
            run / "metadata.json",
            dict(
                id=run.name,
                versions=versions,
                obs=vec.observation_space.shape,
                actions=vec.action_space.shape,
                resume=Path(resume).name if resume else None,
                device=str(model.device),
            ),
        )
        try:
            model.learn(c["steps"], callback=Reports(run, c, vec), reset_num_timesteps=False)
        except StopIteration:
            logging.info("Остановлено")
    finally:
        base.close()
    return run
