import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            yield stream
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path: Path, obj):
    with atomic(path) as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode())


def append(path: Path, row: dict):
    with path.open("a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)


def snapshot(path, model, vec, c):
    actor = model.policy.mlp_extractor.policy_net
    layers = [layer for layer in actor if hasattr(layer, "weight")] + [model.policy.action_net]
    arrays = {
        f"{name}{i}": getattr(layer, name).detach().cpu().numpy()
        for i, layer in enumerate(layers)
        for name in ("weight", "bias")
    }
    with atomic(path) as f:
        np.savez(
            f,
            **arrays,
            mean=vec.obs_rms.mean,
            var=vec.obs_rms.var,
            config=json.dumps(c),
            steps=model.num_timesteps,
        )


class Actor:
    """Portable deterministic inference, no pickle, read-only statistics."""

    def __init__(self, path):
        import io
        import zipfile

        path = Path(path)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                path = io.BytesIO(z.read("actor.npz"))
        with np.load(path, allow_pickle=False) as data:
            self.c = json.loads(str(data["config"]))
            self.steps = int(data["steps"])
            self.mean = data["mean"]
            self.std = np.sqrt(data["var"] + 1e-8)
            self.layers = [
                (data[f"weight{i}"], data[f"bias{i}"]) for i in range(len(self.c["layers"]) + 1)
            ]

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -10, 10).astype(np.float32)
        for w, b in self.layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self.layers[-1]
        return np.clip(w @ x + b, -1, 1)
