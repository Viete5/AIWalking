import json
import math
import subprocess
import sys
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
from imgui_bundle import imgui as ui
from OpenGL import GL as gl
from PIL import Image

from . import panels
from .backend import CompatibilityRenderer
from .config import ROOT, RUNS, config
from .panels import DARK, GOLD, MINT, MUTED, label
from .scene import CAMERAS, MODES, View
from .session import Settings, Trial, trials

PAGES = ["Обзор", "Лаборатория", "Обучение", "Аналитика", "Сравнение"]
DRAW = [panels.library, panels.playground, panels.training, panels.analytics, panels.compare]
FLAGS = ui.WindowFlags_.no_decoration | ui.WindowFlags_.no_move | ui.WindowFlags_.no_saved_settings


def panel(name, x, y, w, h):
    ui.set_next_window_pos((x, y))
    ui.set_next_window_size((w, h))
    ui.begin(name, flags=FLAGS & ~ui.WindowFlags_.no_scrollbar)


def theme():
    from matplotlib import get_data_path

    font = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    io = ui.get_io()
    io.set_ini_filename(None)
    io.fonts.add_font_from_file_ttf(str(font), 16)
    style = ui.get_style()
    style.window_padding = (16, 12)
    style.item_spacing = (8, 9)
    style.frame_padding = (9, 6)
    style.frame_rounding = 5
    style.window_border_size = 0
    style.scrollbar_size = 6
    elevated = (0.105, 0.142, 0.18, 1.0)
    hover = (0.16, 0.25, 0.3, 1.0)
    for key, color in dict(
        window_bg=DARK,
        popup_bg=DARK,
        text=(0.91, 0.94, 0.97, 1),
        button=elevated,
        button_hovered=hover,
        button_active=(0.13, 0.37, 0.31, 1),
        frame_bg=elevated,
        frame_bg_hovered=hover,
        frame_bg_active=hover,
        slider_grab=(0.12, 0.47, 0.39, 1.0),
        check_mark=MINT,
        plot_lines=MINT,
        header=hover,
        header_hovered=hover,
        separator=(0.16, 0.2, 0.24, 1),
        scrollbar_bg=DARK,
    ).items():
        style.set_color_(getattr(ui.Col_, key), color)


class Lab:
    def __init__(self, paths=None):
        self.hidden = self.paused = self.fullscreen = False
        self.hold = self.grid = self.auto_preview = True
        self.page = self.camera = self.mode = 0
        self.speed = 1.0
        self.layers = set()
        self.preset = "planar-fast"
        self.cfg = config()
        self.proc = self.run = None
        self.history = []
        self.stats = {}
        self.next_poll = 0.0
        self.tiles = 1
        self.resume = self.message = self.joint = ""
        self.compare = [""] * 4
        self.views = []
        demo = ROOT / "assets/policies/walker.npz"
        self.load(paths or ([str(demo)] if demo.exists() else []))
        if paths and len(paths) > 1:
            self.page = 4
            self.compare[: len(paths)] = list(map(str, paths))

    def load(self, paths, body="planar", preview=False):
        try:
            group = trials(paths) if paths else [Trial(body=body)]
        except (ValueError, OSError, KeyError) as err:
            self.message = str(err)
            if not self.views:
                raise
            return
        if preview and len(group) == len(self.views) and self.views[0].t.path == paths[0]:
            for v, t in zip(self.views, group, strict=False):
                v.t.actor = t.actor
            return
        self.views = [View(t) for t in group]
        self.s = Settings()
        self.scenario = "Стандарт"
        if group[0].actor and len(group) == 1 and group[0].actor.c["stage"] == 1:
            self.s.target = 0.0
        if preview:
            for i, v in enumerate(self.views):
                v.t.seed += i
            self.s.target = (
                sum(group[0].actor.c["task"]["stages"][group[0].actor.c["stage"] - 1][1:3]) / 2
            )
        self.reset()
        self.message = ""

    def launch(self, resume=None):
        try:
            cfg = config(**self.cfg)
            self.run = RUNS / f"gui_{time.time_ns()}"
            args = (
                ["--resume", self.resume, "--steps", str(cfg["steps"])]
                if resume
                else ["--settings", json.dumps(cfg)]
            )
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "kinesis", "train", "--run", str(self.run), *args]
            )
            self.stats = {}
            self.next_poll = 0
        except ValueError as err:
            self.message = str(err)

    def reset(self):
        for v in self.views:
            v.drag = None
            v.t.reset(self.s)
            v.cam.lookat[:] = [0.12, 0, 0.88]

    def push(self):
        for v in self.views:
            v.t.e.disturb(14)

    def tick(self):
        if all(v.t.done for v in self.views):
            self.reset()
        for v in self.views:
            if self.hold:
                v.apply()
            v.t.tick(self.s)

    def navigate(self, i):
        self.page = i
        self.message = ""
        if i == 3:
            self.layers.update([0, 1, 2, 3, 5])
        else:
            self.layers.clear()
        if i != 4 and len(self.views) > 1:
            self.views = self.views[:1]

    def input(self, w, x, y, width, height):
        io = ui.get_io()
        if not io.want_text_input:
            for key, fn in [
                ("space", lambda: setattr(self, "paused", not self.paused)),
                ("r", self.reset),
                ("p", self.push),
                ("h", lambda: setattr(self, "hidden", not self.hidden)),
                ("f", lambda: setattr(self, "camera", 0)),
                ("g", lambda: setattr(self, "grid", not self.grid)),
                ("c", lambda: setattr(self, "camera", (self.camera + 1) % len(CAMERAS))),
                ("v", lambda: setattr(self, "mode", (self.mode + 1) % len(MODES))),
                ("b", lambda: self.navigate(3 if self.page != 3 else 0)),
                ("t", lambda: self.layers.symmetric_difference_update([5])),
            ]:
                if ui.is_key_pressed(getattr(ui.Key, key), False):
                    fn()
            if ui.is_key_pressed(ui.Key.escape, False):
                if self.hidden:
                    self.hidden = False
                elif self.page:
                    self.navigate(0)
                else:
                    glfw.set_window_should_close(w, True)
            if ui.is_key_pressed(ui.Key.f11, False):
                monitor = glfw.get_primary_monitor()
                mode = glfw.get_video_mode(monitor)
                if self.fullscreen:
                    glfw.set_window_monitor(w, None, *self.bounds, 0)
                else:
                    self.bounds = (*glfw.get_window_pos(w), *glfw.get_window_size(w))
                    glfw.set_window_monitor(w, monitor, 0, 0, *mode.size, mode.refresh_rate)
                self.fullscreen = not self.fullscreen
        mx, my = io.mouse_pos
        rx, ry = (mx - x) / width, 1 - (my - y) / height
        v = self.views[0]
        if v.drag and not ui.is_mouse_down(0):
            if not self.hold:
                v.apply()
            v.drag = None
        if io.want_capture_mouse or not (0 < rx < 1 and 0 < ry < 1):
            return
        if io.key_shift and ui.is_mouse_clicked(0) and len(self.views) == 1:
            v.pick(rx, ry, width / height)
        if v.drag:
            v.pull(rx, ry, width / height)
            return
        dx, dy = io.mouse_delta
        for v in self.views:
            if ui.is_mouse_down(0) or ui.is_mouse_down(1):
                self.camera = 7
                action = (
                    mj.mjtMouse.mjMOUSE_ROTATE_V
                    if ui.is_mouse_down(0)
                    else mj.mjtMouse.mjMOUSE_MOVE_V
                )
                mj.mjv_moveCamera(v.t.e.p.m, action, dx / height, dy / height, v.scene, v.cam)
            if io.mouse_wheel:
                v.cam.distance = float(
                    np.clip(v.cam.distance * math.exp(-0.09 * io.mouse_wheel), 1, 16)
                )

    def controls(self, W, H, left, right):
        t = self.views[0].t
        e = t.e
        panel("top", 0, 0, W, 58)
        label("K I N E S I S", MINT, 23)
        ui.same_line(left + 17)
        ui.set_next_item_width(151)
        self.camera = ui.combo("##cam", self.camera, CAMERAS)[1]
        ui.same_line()
        ui.set_next_item_width(149)
        self.mode = ui.combo("##mode", self.mode, MODES)[1]
        ui.same_line()
        self.grid = ui.checkbox("Сетка", self.grid)[1]
        ui.same_line(W - right + 16)
        label(
            f"{e.body.upper()}   /   {e.p.m.nu} DOF    •    {ui.get_io().framerate:.0f} FPS",
            MUTED,
            15,
        )
        ui.end()
        panel("nav", 0, 59, left, H - 59)
        panels.heading("РАБОЧАЯ СРЕДА")
        for i, name in enumerate(PAGES):
            ui.push_style_color(ui.Col_.text, MINT if i == self.page else MUTED)
            if ui.button(name, (-1, 37)):
                self.navigate(i)
            ui.pop_style_color()
        ui.spacing()
        ui.separator()
        for title, val in [
            ("Дистанция", f"{e.distance:.2f} м"),
            ("Скорость", f"{e.speed:.2f} м/с"),
            ("Шаги", str(e.steps)),
            ("Работа", f"{e.work / 1000:.2f} кДж"),
        ]:
            label(title)
            label(val, MINT if title == "Дистанция" else (0.92, 0.94, 0.98, 1), 20)
        ui.end()
        panel("info", W - right, 59, right, H - 59)
        label(PAGES[self.page], (0.93, 0.95, 0.98, 1), 21)
        if self.message:
            ui.text_wrapped(self.message)
        DRAW[self.page](self)
        ui.end()
        panel("play", left, H - 70, W - left - right, 70)
        if ui.button("Пуск" if self.paused else "Пауза", (84, 36)):
            self.paused = not self.paused
        ui.same_line()
        if ui.button("Шаг", (64, 36)):
            self.paused = True
            self.tick()
        ui.same_line()
        if ui.button("Заново", (85, 36)):
            self.reset()
        ui.same_line()
        ui.set_next_item_width(80)
        speeds = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
        self.speed = speeds[
            ui.combo("##time", speeds.index(self.speed), [f"{s:g}×" for s in speeds])[1]
        ]
        ui.same_line()
        label(f"{e.count * 0.02:05.2f} с", MINT, 17)
        ui.end()

    def draw(self, w, context):
        W, H = glfw.get_window_size(w)
        fw, fh = glfw.get_framebuffer_size(w)
        sx, sy = fw / W, fh / H
        left, r, y, b = (0, 0, 0, 0) if self.hidden else (169, 331, 59, 71)
        width, height = W - left - r, H - y - b
        self.input(w, left, y, width, height)
        if not self.hidden:
            self.controls(W, H, left, r)
        n = len(self.views)
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        cw, ch = width / cols, height / rows
        gl.glClearColor(0.04, 0.055, 0.07, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        for i, v in enumerate(self.views):
            x0 = left + i % cols * cw
            y0 = y + i // cols * ch
            distance = v.cam.distance
            if n > 1:
                v.cam.distance = max(distance, 2.95 * ch / cw, 3.8)
            v.update(self.camera, self.mode, self.grid, self.layers)
            v.cam.distance = distance
            rect = mj.MjrRect(
                round(x0 * sx), round(fh - (y0 + ch) * sy), round(cw * sx), round(ch * sy)
            )
            mj.mjr_render(rect, v.scene, context)
            if not self.hidden:
                t = v.t
                caption = f"{t.actor.steps:,} PPO" if t.actor else "RANDOM"
                if self.page == 2:
                    caption = "EVAL   /   " + caption
                if n > 1:
                    caption = f"{i + 1:02}   {caption}"
                if cw < 245:
                    caption = f"{i + 1:02}   EVAL"
                if t.done:
                    caption += "   •   СТОП"
                ui.get_background_draw_list().add_text(
                    (x0 + 14, y0 + 16), ui.get_color_u32(MINT if t.actor else GOLD), caption
                )


def run(paths=None, frames=0, capture=None, setup=None, size=(1280, 780)):
    if not glfw.init():
        raise RuntimeError("GLFW требует дисплей")
    glfw.window_hint(glfw.SAMPLES, 4)
    if capture:
        glfw.window_hint(glfw.VISIBLE, 0)
    w = glfw.create_window(*size, "KINESIS   /   Learning to Walk", None, None)
    if not w:
        raise RuntimeError("Контекст OpenGL недоступен")
    glfw.set_window_size_limits(w, 1010, 600, glfw.DONT_CARE, glfw.DONT_CARE)
    glfw.make_context_current(w)
    glfw.swap_interval(1)
    ui.create_context()
    theme()
    renderer = CompatibilityRenderer(w)
    lab = Lab(paths)
    if setup:
        setup(lab)
    context = mj.MjrContext(lab.views[0].t.e.p.m, 150)
    previous = time.monotonic()
    elapsed = 0.0
    count = 0
    try:
        while not glfw.window_should_close(w):
            glfw.poll_events()
            if min(glfw.get_framebuffer_size(w)) <= 0:
                glfw.wait_events_timeout(0.1)
                continue
            renderer.process_inputs()
            ui.new_frame()
            now = time.monotonic()
            if not lab.paused:
                elapsed += min(0.1, now - previous) * lab.speed
                while elapsed >= 0.02:
                    lab.tick()
                    elapsed -= 0.02
            previous = now
            lab.draw(w, context)
            ui.render()
            renderer.render(ui.get_draw_data())
            count += 1
            if count == frames and capture:
                width, height = glfw.get_framebuffer_size(w)
                pixels = gl.glReadPixels(0, 0, width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
                Image.frombytes("RGB", (width, height), pixels).transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                ).resize(size, Image.Resampling.LANCZOS).save(capture)
            glfw.swap_buffers(w)
            if frames and count >= frames:
                break
    finally:
        if lab.proc and lab.proc.poll() is None:
            for _ in range(100):
                if lab.run.exists():
                    (lab.run / "stop").touch()
                    break
                time.sleep(0.05)
            lab.proc.wait(timeout=60)
        context.free()
        renderer.shutdown()
        ui.destroy_context()
        glfw.destroy_window(w)
        glfw.terminate()
