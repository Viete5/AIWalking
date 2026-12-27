import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("KINESIS_RUNS", "runs"))


def read(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text("utf8"))


def config(preset: str = "planar-fast", **changes) -> dict:
    presets = read("training")
    c = presets["default"]
    for update in (presets[preset], changes):
        c = {
            **c,
            **{k: v for k, v in update.items() if v is not None},
            "ppo": {**c["ppo"], **update.get("ppo", {})},
        }
    if not c["envs"]:
        c["envs"] = min(8, max(1, (os.cpu_count() or 2) // 2))
    n = c["ppo"]["n_steps"] * c["envs"]
    if (
        min(c[k] for k in ["steps", "save", "evaluate", "episodes", "envs"]) < 1
        or not 1 <= c["stage"] <= 7
        or not 0 <= c["smooth"] < 1
        or c["seed"] < 0
        or c["ppo"]["n_epochs"] < 1
        or c["ppo"]["learning_rate"] <= 0
        or not 0 < c["ppo"]["gamma"] <= 1
        or not 0 <= c["ppo"]["gae_lambda"] <= 1
        or c["ppo"]["clip_range"] <= 0
        or c["ppo"]["max_grad_norm"] <= 0
    ):
        raise ValueError("Проверьте бюджет, интервалы, этап и сглаживание")
    if n < 2 or c["ppo"]["batch_size"] < 2 or n % c["ppo"]["batch_size"]:
        raise ValueError("batch_size должен делить n_steps × envs без остатка")
    return c
