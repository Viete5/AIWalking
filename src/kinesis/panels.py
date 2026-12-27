import csv
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from imgui_bundle import imgui as ui

from .config import ROOT, RUNS, config
from .physics import SURFACES
from .scene import LAYERS
from .session import Settings

MINT = (0.41, 0.90, 0.70, 1.0)
BLUE = (0.44, 0.65, 1.0, 1.0)
MUTED = (0.58, 0.65, 0.72, 1.0)
GOLD = (0.97, 0.73, 0.33, 1.0)
DARK = (0.075, 0.096, 0.12, 1.0)


def label(text, color=MUTED, size=14):
    ui.push_font(None, size)
    ui.text_colored(color, text)
    ui.pop_font()


def heading(text):
    ui.spacing()
    label(text, MINT, 14)
    ui.spacing()


def select(key, value, items):
    ui.set_next_item_width(-1)
    return items[ui.combo("##" + key, items.index(value), items)[1]]


def plot(rows, key, title):
    values = np.asarray([float(r[key]) for r in rows if r.get(key) not in (None, "")], np.float32)
    if len(values):
        label(f"{title}    {values[-1]:.3f}")
        ui.plot_lines("##" + key, values, graph_size=(-1, 48))


def files():
    return sorted(ROOT.glob("assets/policies/*.npz")) + sorted(
        RUNS.glob("*/*.zip"), key=lambda f: f.stat().st_mtime, reverse=True
    )


def choose(key, default=""):
    choices = [""] + [str(p) for p in files()]
    if default not in choices:
        choices.append(default)
    ui.set_next_item_width(-1)
    return choices[
        ui.combo(
            "##" + key,
            choices.index(default),
            [
                f"{Path(f).parent.name} / {Path(f).stem}" if f else "Выбрать checkpoint"
                for f in choices
            ],
        )[1]
    ]


def playground(a):
    s = a.s
    t = a.views[0].t
    heading("СЦЕНАРИЙ")
    presets = {
        "Стандарт": {},
        "Лёд": dict(friction=0.07),
        "Луна": dict(gravity=1.62),
        "Перегрузка": dict(gravity=14),
        "Ветер": dict(wind=36),
        "Отказ привода": dict(failure=True),
        "Подъём": dict(surface="up"),
        "Спуск": dict(surface="down"),
        "Препятствия": dict(surface="obstacles"),
        "Боковой толчок • 3D": dict(lateral=True),
    }
    name = select("preset", a.scenario, list(presets))
    if name != a.scenario:
        a.scenario = name
        a.s = s = Settings(**presets[name])
        a.reset()
    new = select("terrain", s.surface, SURFACES)
    if new != s.surface:
        s.surface = new
        a.reset()
    heading("ФИЗИКА")
    changed = False
    for attr, title, lo, hi in [
        ("target", "Цель, м/с", 0, 2.5),
        ("angle", "Курс, рад", -3.14, 3.14),
        ("gravity", "g, м/с²", 0.5, 20),
        ("friction", "Трение", 0.02, 2),
        ("mass", "Масса ×", 0.35, 2),
        ("strength", "Момент ×", 0, 1.8),
        ("wind", "Ветер, Н", 0, 120),
    ]:
        if attr == "angle" and not t.e.full:
            continue
        ui.set_next_item_width(-112)
        update, val = ui.slider_float(title, getattr(s, attr), lo, hi, "%.2f")
        if update:
            setattr(s, attr, val)
            changed = True
    label("Отключить привод")
    names = ["Все работают"] + [t.e.p.m.actuator(i).name for i in range(t.e.p.m.nu)]
    idx = names.index(select("motor", names[s.disabled + 1], names)) - 1
    changed |= idx != s.disabled
    s.disabled = idx
    update, s.pushes = ui.checkbox("Случайные толчки", s.pushes)
    if changed or update:
        for v in a.views:
            s.apply(v.t.e)
            v.t.obs = v.t.e.observe()
    if s != Settings():
        label("Вне базового режима", GOLD)
    if ui.button("Толчок   P", (120, 31)):
        a.push()
    ui.same_line()
    if ui.button("Сброс", (-1, 31)):
        a.scenario = "Стандарт"
        a.s = Settings()
        a.reset()
    a.hold = ui.checkbox("Тянуть при удержании", a.hold)[1]
    label("Shift + ЛКМ на сегменте")
    if a.views[0].drag:
        label(f"{np.linalg.norm(a.views[0].force):.1f} Н", GOLD)


def analytics(a):
    t = a.views[0].t
    heading("СЛОИ")
    for i, name in enumerate(LAYERS):
        if i % 2:
            ui.same_line(161)
        if ui.checkbox(name, i in a.layers)[0]:
            a.layers.symmetric_difference_update([i])
    rows = t.trace.rows
    if not rows:
        label("Запустите симуляцию")
        return
    heading("БИОМЕХАНИКА")
    plot(rows, "speed", "Скорость, м/с")
    plot(rows, "power", "Мощность, Вт")
    for key, title in [
        ("length", "Шаг, м"),
        ("cadence", "Темп, шаг/мин"),
        ("double", "Двойная опора"),
        ("symmetry", "Симметрия опоры"),
        ("slip", "Скольжение, м/с"),
        ("mae", "Ошибка, м/с"),
        ("work", "Работа, Дж"),
    ]:
        ui.text(f"{title}    {rows[-1][key]:.2f}")
    if ui.button("Экспорт  CSV + JSON", (-1, 33)):
        path = Path("exports") / str(time.time_ns())
        t.trace.export(path)
        a.message = str(path)
    heading("СУСТАВЫ")
    names = [t.e.p.m.actuator(i).name for i in range(t.e.p.m.nu)]
    a.joint = select("joint", a.joint if a.joint in names else names[0], names)
    for k, title in [
        ("q", "Угол, рад"),
        ("v", "Скорость, рад/с"),
        ("tau", "Момент, Н·м"),
        ("power", "Мощность, Вт"),
    ]:
        plot(rows, a.joint + "_" + k, title)
    for side in ("left", "right"):
        label(side + "  опора / перенос, с")
        ui.text(f"{rows[-1][side + '_stance']:.2f}   /   {rows[-1][side + '_swing']:.2f}")


def compare(a):
    heading("СИНХРОННЫЙ ТЕСТ")
    for i, path in enumerate(a.compare):
        a.compare[i] = choose(str(i), path)
    if ui.button("Сравнить", (-1, 34)):
        paths = list(filter(bool, a.compare))
        if len(paths) >= 2:
            a.load(paths)
        else:
            a.message = "Выберите 2–4 модели"
    for i, v in enumerate(a.views):
        e = v.t.e
        heading(f"{i + 1:02}   /   {Path(v.t.path).stem if v.t.path else 'Random'}")
        ui.text(f"{e.distance:.2f} м    {e.count * 0.02:.2f} с    {e.steps} шаг.")
        ui.text(f"{e.distance / max(0.02, e.count * 0.02):.2f} м/с    {e.work:.0f} Дж")
        label(f"Падения  {v.t.falls}    MAE  {e.error / max(1, e.count):.2f}")
    ui.set_next_item_width(-100)
    changed, target = ui.slider_float("Цель, м/с", a.s.target, 0, 2.5, "%.2f")
    if changed:
        a.s.target = target
        for v in a.views:
            v.t.e.target = target
            v.t.obs = v.t.e.observe()
    if ui.button("Общий толчок", (-1, 30)):
        a.push()
    if len(a.views) >= 2 and ui.button("Записать тест в MP4", (-1, 32)):
        out = f"exports/compare-{time.time_ns()}.mp4"
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "kinesis",
                "record",
                "--models",
                *[str(v.t.path) for v in a.views],
                "--output",
                out,
            ]
        )
        a.message = out


def training(a):
    heading("ОБУЧЕНИЕ   /   PPO")
    active = a.proc and a.proc.poll() is None
    if a.proc and not active and a.proc.returncode:
        label("Ошибка. См. журнал процесса", GOLD)
    if a.run and a.run.exists():
        if ui.button("Открыть папку запуска", (-1, 29)):
            import webbrowser

            if sys.platform == "darwin":
                subprocess.Popen(["open", str(a.run)])
            elif sys.platform == "win32":
                import os

                os.startfile(a.run)
            else:
                webbrowser.open(a.run.resolve().as_uri())
        if active:
            for cmd, title in [
                ("pause", "Продолжить" if (a.run / "pause").exists() else "Пауза"),
                ("save", "Сохранить"),
                ("stop", "Стоп"),
            ]:
                if cmd != "pause":
                    ui.same_line()
                if ui.button(title):
                    path = a.run / cmd
                    if cmd == "pause" and path.exists():
                        path.unlink()
                    else:
                        path.touch()
        ui.set_next_item_width(100)
        a.tiles = [1, 4, 9, 16, 25][
            ui.combo("Агенты", [1, 4, 9, 16, 25].index(a.tiles), ["1", "4", "9", "16", "25"])[1]
        ]
        label("Отдельные среды оценки", BLUE)
        path = a.run / "progress.json"
        if path.exists():
            if time.monotonic() > a.next_poll:
                a.next_poll = time.monotonic() + 2
                a.stats = json.loads(path.read_text())
                with (a.run / "metrics.csv").open() as f:
                    a.history = list(deque(csv.DictReader(f), maxlen=200))
                actor = a.run / "latest.npz"
                if a.auto_preview and actor.exists():
                    a.load([str(actor)] * a.tiles, preview=True)
            r = a.stats
            if r:
                ui.text(f"{r['steps']:,}    /    {r['fps']} шаг/с")
                label(f"{r['seconds']:.0f} с     Этап {r['stage']}     Обновлений {r['updates']}")
                for key, name in [
                    ("reward", "Награда"),
                    ("length", "Длина"),
                    ("speed", "Скорость"),
                ]:
                    plot(a.history, key, name)
                for key in ("error", "work", "loss", "approx_kl", "entropy_loss", "fall"):
                    if r[key] is not None:
                        label(f"{key}   {r[key]:.4f}")
    if active:
        return
    new = select(
        "cfg", a.preset, ["planar-fast", "planar-full", "humanoid", "research", "smoke-test"]
    )
    if new != a.preset:
        a.preset = new
        a.cfg = config(new)
    c = a.cfg
    for key, items in [
        ("control", ["pd", "torque"]),
        ("reward", ["full", "minimal", "energy", "slip"]),
        ("backend", ["dummy", "subproc"]),
        ("device", ["cpu", "mps", "cuda"]),
    ]:
        c[key] = select(key, c[key], items)
    for key in ("steps", "envs", "seed", "stage", "save", "evaluate", "episodes"):
        ui.set_next_item_width(154)
        c[key] = ui.input_int(key, c[key])[1]
    for k in ("curriculum", "randomize", "norm_reward"):
        c[k] = ui.checkbox(k, c[k])[1]
    if ui.collapsing_header("Гиперпараметры PPO"):
        for k, v in c["ppo"].items():
            ui.set_next_item_width(120)
            c["ppo"][k] = (
                ui.input_int(k, v) if isinstance(v, int) else ui.input_float(k, v, format="%.5f")
            )[1]
    if ui.button("Начать с нуля", (-1, 32)):
        a.launch()
    label("Продолжение • доверенный ZIP", GOLD)
    a.resume = choose("resume", a.resume)
    if a.resume.endswith(".zip") and ui.button("Продолжить из ZIP", (-1, 30)):
        a.launch(a.resume)


def library(a):
    heading("ПОЛИТИКА")
    t = a.views[0].t
    if t.actor:
        ui.text(f"{t.actor.steps:,} решений PPO")
        label(f"{t.e.body}    /    {t.e.control.upper()}    /    seed {t.actor.c['seed']}")
    else:
        label("Случайные действия", GOLD)
    path = choose("load")
    if path:
        a.load([path])
    for body, title in [("planar", "Planar"), ("humanoid", "Humanoid")]:
        if ui.button(title + "  /  Random", (-1, 31)):
            a.load([], body)
    heading("В РЕАЛЬНОМ ВРЕМЕНИ")
    if t.trace.rows:
        plot(t.trace.rows, "speed", "Скорость, м/с")
        plot(t.trace.rows, "power", "Мощность, Вт")
    heading("ОПОРА")
    for i, side in enumerate(["Левая", "Правая"]):
        label(
            side + "    " + ("Контакт" if t.e.contacts[i] else "Нет контакта"),
            MINT if t.e.contacts[i] else MUTED,
        )
    heading("УПРАВЛЕНИЕ")
    for txt in [
        "Пробел    Пауза",
        "R    Новый эпизод",
        "P    Толчок",
        "H    Скрыть панели",
        "Shift + ЛКМ    Сила",
    ]:
        label(txt)
