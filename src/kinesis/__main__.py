import argparse
import json
import logging
import os
from pathlib import Path

from .config import config, read


def parser():
    p = argparse.ArgumentParser(
        description="KINESIS • Learning to Walk. Без аргументов открывает лабораторию."
    )
    commands = p.add_subparsers(dest="command")
    train = commands.add_parser("train", help="Обучить PPO без графики")
    train.add_argument("--preset", choices=list(read("training"))[1:], default="planar-fast")
    train.add_argument(
        "--resume", type=Path, help="Только собственный доверенный ZIP, содержит pickle"
    )
    train.add_argument("--settings", help=argparse.SUPPRESS)
    train.add_argument("--run", type=Path, help="Новый каталог результатов")
    train.add_argument("--device", choices=["cpu", "cuda", "mps"])
    train.add_argument("--backend", choices=["dummy", "subproc"])
    train.add_argument("--control", choices=["pd", "torque"])
    train.add_argument("--reward", choices=["full", "minimal", "energy", "slip"])
    train.add_argument(
        "--steps", type=int, help="Дополнительные шаги, с округлением вверх до rollout"
    )
    train.add_argument("--envs", type=int, help="Число сред, 0 для автовыбора")
    for key in ("seed", "save", "evaluate", "episodes", "stage"):
        train.add_argument("--" + key, type=int)
    for k in ("randomize", "curriculum"):
        train.add_argument("--" + k, action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--lr", type=float, help="Скорость обучения")
    play = commands.add_parser("play", help="Открыть политику в лаборатории")
    play.add_argument("--checkpoint", type=Path)
    play.add_argument("--frames", type=int, default=0, help="Ограничить число кадров для теста")
    evaluate = commands.add_parser(
        "evaluate", help="Независимые эпизоды, замороженная нормализация"
    )
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--episodes", type=int, default=20)
    evaluate.add_argument("--seed", type=int, default=81000)
    evaluate.add_argument("--stage", type=int, choices=range(1, 8))
    evaluate.add_argument("--output", type=Path, help="JSON всех эпизодов")
    compare = commands.add_parser("compare", help="Синхронно сравнить от 2 до 4 политик")
    compare.add_argument("--models", nargs="+", required=True)
    commands.add_parser("doctor", help="Проверить версии, графику, FFmpeg и устройства")
    bench = commands.add_parser("benchmark", help="Сравнить CPU и доступные ускорители")
    bench.add_argument("--render", action="store_true")
    bench.add_argument("--steps", type=int, default=2048)
    exp = commands.add_parser("experiment", help="Запустить протокол с независимыми seed")
    exp.add_argument(
        "--name",
        choices=["reward-ablation", "curriculum", "randomization", "impulse", "physics", "control"],
        required=True,
    )
    exp.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    exp.add_argument("--steps", type=int, default=500000)
    exp.add_argument("--episodes", type=int, default=10)
    rec = commands.add_parser("record", help="Экспортировать MP4 или GIF через FFmpeg")
    group = rec.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint")
    group.add_argument("--models", nargs="+")
    rec.add_argument(
        "--mode", choices=["walk", "push", "physics", "analysis", "orbit"], default="walk"
    )
    rec.add_argument("--fps", type=int, choices=[30, 60], default=30)
    rec.add_argument("--seconds", type=float, default=8)
    rec.add_argument("--captions", action="store_true")
    rec.add_argument("--output", required=True)
    assets = commands.add_parser(
        "export-readme-assets", help="Обновить реальные графики, кадры и GIF"
    )
    assets.add_argument("--run", required=True, type=Path)
    assets.add_argument("--checkpoint", type=Path)
    return p


def execute(a):
    cmd = a.command
    if cmd == "train":
        from .training import load_config, train

        cfg = (
            load_config(a.resume)
            if a.resume
            else json.loads(a.settings)
            if a.settings
            else config(a.preset)
        )
        for key in (
            "device",
            "steps",
            "envs",
            "seed",
            "control",
            "stage",
            "backend",
            "reward",
            "curriculum",
            "randomize",
            "save",
            "evaluate",
            "episodes",
        ):
            value = getattr(a, key)
            if value is not None:
                if a.resume and key in ("envs", "seed", "control") and value != cfg[key]:
                    raise ValueError(f"При продолжении сохраните {key}")
                cfg[key] = value
        if a.lr is not None:
            cfg["ppo"]["learning_rate"] = a.lr
        train(cfg, a.resume, a.run)
    elif cmd in ("play", "compare", None):
        from .app import run

        if cmd == "compare":
            if not 2 <= len(a.models) <= 4:
                raise ValueError("Укажите 2–4 модели")
            run(a.models)
        else:
            run([a.checkpoint] if getattr(a, "checkpoint", None) else None, getattr(a, "frames", 0))
    elif cmd == "evaluate":
        from .evaluation import evaluate, mean
        from .storage import Actor, write

        rows = evaluate(Actor(a.checkpoint), a.episodes, a.seed, a.stage)
        if a.output:
            write(a.output, rows)
        print(json.dumps(mean(rows), indent=2))
    elif cmd == "record":
        from .video import record

        record(
            a.models or [a.checkpoint],
            a.output,
            a.mode,
            a.fps,
            seconds=a.seconds,
            captions=a.captions,
        )
    elif cmd == "experiment":
        from .experiment import experiment

        experiment(a.name, a.seeds, a.steps, a.episodes)
    elif cmd == "export-readme-assets":
        from .gallery import export

        export(a.run, a.checkpoint)
    else:
        from .bench import benchmark, doctor

        if cmd == "benchmark":
            benchmark(a.steps, a.render)
        else:
            print(json.dumps(doctor(), indent=2))


def main():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = parser()
    try:
        args = p.parse_args()
        for field in ("episodes", "steps", "seconds"):
            value = getattr(args, field, None)
            if value is not None and value <= 0:
                p.error(f"--{field} должен быть положительным")
        execute(args)
    except (OSError, ValueError, RuntimeError, KeyError) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
