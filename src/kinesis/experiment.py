from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import t

from .config import config
from .evaluation import evaluate, mean
from .storage import Actor, append, write

PROTOCOLS = {
    "reward-ablation": {k: {"reward": k} for k in ("minimal", "energy", "slip", "full")},
    "curriculum": {"direct": {}, "stages": {"curriculum": True, "stage": 1}},
    "randomization": {"fixed": {}, "random": {"randomize": True}},
    "impulse": {"baseline": {}},
    "physics": {"baseline": {}},
    "control": {"pd": {}, "torque": {"control": "torque"}},
}


def conditions(name):
    if name == "impulse":
        return [{"push": v} for v in (0, 5, 10, 15, 20, 25, 30)]
    if name == "physics":
        return [{}] + [
            {k: v}
            for k, values in [("mass", (0.8, 1.2)), ("gravity", (6, 13)), ("friction", (0.15, 1.4))]
            for v in values
        ]
    if name == "randomization":
        return [{"friction": 0.35, "gravity": 10.6, "mass": 1.11}]
    return [{}]


def summarize(values):
    n = len(values)
    avg = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else None
    ci = float(t.ppf(0.975, n - 1) * std / np.sqrt(n)) if n >= 3 else None
    return {"mean": avg, "sd": std, "half_ci95": ci, "n": n}


def experiment(name, seeds, steps, episodes):
    from .training import train

    if len(set(seeds)) != len(seeds):
        raise ValueError("Нужны разные seed")
    folder = Path("exports") / (name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    write(
        folder / "protocol.json",
        dict(
            name=name,
            seeds=seeds,
            steps=steps,
            episodes=episodes,
            conditions=conditions(name),
            variants=PROTOCOLS[name],
        ),
    )
    groups = defaultdict(list)
    for variant, changes in PROTOCOLS[name].items():
        for seed in seeds:
            run = train(config("research", seed=seed, steps=steps, **changes))
            actor = Actor(run / "latest.npz")
            for scenario in conditions(name):
                key = variant + " " + " ".join(f"{k}={v}" for k, v in scenario.items())
                rows = evaluate(actor, episodes, seed=910000, stage=4, conditions=scenario)
                for row in rows:
                    append(
                        folder / "raw.csv",
                        dict(
                            group=key, training_seed=seed, run=run.name, budget=actor.steps, **row
                        ),
                    )
                groups[key].append(mean(rows))
    results = {
        g: {metric: summarize([r[metric] for r in rows]) for metric in rows[0]}
        for g, rows in groups.items()
    }
    write(folder / "statistics.json", results)
    report(folder, name, results, seeds, steps, episodes)
    print(folder)
    return folder


def report(folder, name, results, seeds, steps, episodes):
    from matplotlib.figure import Figure

    lines = [
        f"# KINESIS • {name}",
        f"Бюджет на модель {steps}. Seed {seeds}. Эпизодов оценки на условие {episodes}.",
        "Каждая точка усредняет отдельные запуски. Интервалы Стьюдента показаны при n ≥ 3.",
        "| Группа | Дистанция, м | Успех | Без падения |",
        "|---|---:|---:|---:|",
    ]
    fig = Figure(figsize=(10, 6), facecolor="#111922", layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    fig.suptitle(
        f"KINESIS     /     {name}      •      n = {len(seeds)}      •      {steps:,} steps",
        color="white",
    )
    for ax, metric, title in zip(
        axes, ("distance", "fall"), ("Дистанция, м", "Доля без падений"), strict=False
    ):
        ax.set_facecolor("#111922")
        ax.set_title(title, color="#68E5B2", pad=18)
        ax.tick_params(colors="white")
        ax.grid(axis="x", alpha=0.15)
        for group, stats in results.items():
            value = stats[metric]
            x = value["mean"] if metric == "distance" else 1 - value["mean"]
            ax.errorbar(x, group, xerr=value["half_ci95"], fmt="o", color="#68E5B2", capsize=4)
        if metric == "fall":
            ax.set_xlim(min(-0.05, ax.get_xlim()[0]), max(1.05, ax.get_xlim()[1]))
    for group, r in results.items():
        lines.append(
            f"| {group} | {r['distance']['mean']:.2f} | {r['success']['mean']:.2%} | {1 - r['fall']['mean']:.2%} |"
        )
    for ext in ("svg", "png", "pdf"):
        fig.savefig(folder / f"report.{ext}", dpi=150)
    (folder / "report.md").write_text(
        "\n\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:]) + "\n\n![Оценка](report.png)\n"
    )
