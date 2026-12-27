"""Regenerate portfolio assets directly from a local PPO run."""

import copy
import csv
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

from .config import ROOT
from .scene import View
from .session import Settings, Trial
from .video import font, record

ASSETS = ROOT / "docs/assets"


def charts(run):
    with (run / "evaluation.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = np.array([int(r["timesteps"]) for r in rows]) / 1000
    fields = [
        ("reward", "Return"),
        ("duration", "Time upright  /  s"),
        ("distance", "Distance  /  m"),
        ("speed", "Velocity  /  m s⁻¹"),
        ("success", "Success fraction"),
        ("fall", "Fall fraction"),
        ("work", "Absolute work  /  J"),
        ("error", "Speed MAE  /  m s⁻¹"),
    ]
    fig = Figure(figsize=(14, 6.3), facecolor="#10171E", layout="constrained")
    for ax, (key, title) in zip(fig.subplots(2, 4).flat, fields, strict=True):
        ax.set_facecolor("#10171E")
        ax.set_title(title, loc="left", pad=17, color="#EEF2F7", fontsize=13)
        ax.tick_params(colors="#94A7BC", length=0, pad=8)
        ax.grid(alpha=0.12)
        ax.spines[:].set_visible(False)
        y = [float(r[key]) for r in rows]
        ax.plot(x, y, color="#68E5B2", lw=2)
        ax.scatter(x[-1], y[-1], color="#68E5B2", s=22)
        ax.set_xlabel("PPO   /   1k steps", color="#94A7BC", labelpad=6)
    fig.savefig(ASSETS / "plots/evaluation.png", dpi=145)


def banner(checkpoint):
    t = Trial(checkpoint)
    v = View(t)
    p = t.e.p
    trail = []
    for i in range(186):
        if t.done:
            break
        t.tick(Settings())
        if i in (92, 115, 139, 162):
            v.update()
            trail.append(
                [
                    copy.copy(g)
                    for g in v.scene.geoms[: v.scene.ngeom]
                    if g.objtype == mj.mjtObj.mjOBJ_GEOM
                    and g.objid >= 0
                    and p.m.geom_group[g.objid] == 1
                ]
            )
    v.cam.lookat[:] = [p.d.xpos[1, 0] - 1.95, 0, 0.91]
    v.cam.distance = 3.58
    v.cam.azimuth = 100
    v.cam.elevation = -10
    v.update(camera=7)
    with mj.Renderer(p.m, 640, 1920, max_geom=1200) as renderer:
        renderer.update_scene(p.d, camera=v.cam, scene_option=v.opt)
        sc = renderer.scene
        v.decorate(sc, 5, True, ())
        for i, pose in enumerate(trail):
            for old in pose:
                g = sc.geoms[sc.ngeom]
                sc.ngeom += 1
                mj.mjv_initGeom(
                    g,
                    old.type,
                    old.size.astype(float),
                    old.pos.astype(float),
                    old.mat.ravel().astype(float),
                    np.array([0.3, 0.83, 0.76, 0.045 + i * 0.043], np.float32),
                )
        raw = renderer.render()
    mix = np.interp(np.arange(1920), [0, 760, 1350, 1920], [0.96, 0.79, 0.02, 0.08])
    im = Image.fromarray(
        ((1 - mix[None, :, None]) * raw + mix[None, :, None] * np.array([9, 14, 20])).astype(
            "uint8"
        )
    )
    draw = ImageDraw.Draw(im)
    mint = "#68E5B2"
    draw.line((111, 131, 171, 131), mint, width=4)
    draw.text(
        (191, 115), "LOCOMOTION    /    REINFORCEMENT LEARNING", font=font(23, True), fill=mint
    )
    draw.text((98, 165), "KINESIS", font=font(174, True), fill="#EEF3F8")
    draw.text((112, 371), "Learning to Walk", font=font(60), fill="#D4DEE9")
    draw.text(
        (114, 511),
        f"MuJoCo     /     {p.m.nu:02} ACTUATORS     /     PPO   {t.actor.steps:,}",
        font=font(24),
        fill="#91A5BB",
    )
    im.save(ASSETS / "banner.png", optimize=True)


def anatomy():
    t = Trial(body="humanoid")
    p = t.e.p
    v = View(t)
    v.cam.azimuth = 175
    v.cam.elevation = -5
    v.update(7, grid=False)
    with mj.Renderer(p.m, 850, 1200) as renderer:
        renderer.update_scene(p.d, camera=v.cam, scene_option=v.opt)
        image = Image.fromarray(renderer.render())
        cam = renderer.scene.camera[0]

        def project(pt):
            delta = pt - cam.pos
            scale = 425 / np.tan(np.deg2rad(19)) / (delta @ cam.forward)
            return (
                int(600 + scale * (delta @ np.cross(cam.forward, cam.up))),
                int(425 - scale * (delta @ cam.up)),
            )

        draw = ImageDraw.Draw(image)
        for i, (name, body, n, y) in enumerate(
            [
                ("Spine", "chest", 3, 278),
                ("Shoulder", "right_arm", 2, 160),
                ("Elbow", "left_forearm", 1, 337),
                ("Hip", "right_thigh", 3, 450),
                ("Knee", "right_shin", 1, 590),
                ("Ankle", "right_foot", 2, 733),
            ]
        ):
            x0 = 90 if i % 2 else 872
            end = project(p.d.xpos[p.m.body(body).id])
            x, y1 = end
            draw.line(
                [(x0, y + 43), (x0 + 220, y + 43), end]
                if i % 2
                else [(x0 + 220, y + 43), (x0, y + 43), end],
                fill="#68E5B2",
                width=2,
            )
            draw.ellipse((x - 6, y1 - 6, x + 6, y1 + 6), fill="#68E5B2")
            draw.text((x0, y), f"{name}   /   {n}", font=font(24, True), fill="white")
        draw.text((80, 48), "HUMANOID     /     21 ACTIVE DOF", font=font(26, True), fill="#68E5B2")
        image.save(ASSETS / "diagrams/humanoid.png")


def screenshots(run_dir, checkpoint, early):
    from .app import run

    for page, name in enumerate(("main", "playground", "training", "analytics", "comparison")):

        def setup(a, index=page):
            a.navigate(index)
            a.paused = True
            if index == 2:
                a.run = run_dir
                a.tiles = 4
                a.load([str(run_dir / "latest.npz")] * 4, preview=True)
            if index == 1:
                a.mode = 5
            for _ in range(86 if index != 4 else 81):
                a.tick()
            for v in a.views:
                v.cam.lookat[:2] = v.t.e.p.d.xpos[1, :2]

        run(
            [checkpoint] if page != 4 else [early, checkpoint],
            frames=6,
            capture=ASSETS / f"screenshots/{name}.png",
            setup=setup,
            size=(1340, 800),
        )


def export(run: Path, checkpoint=None):
    files = sorted(run.glob("step-*.zip"), key=lambda f: int(f.stem.split("-")[1]))
    if len(files) < 2:
        raise ValueError("Нужны минимум две контрольные точки")
    checkpoint = checkpoint or files[-1]
    early = files[max(1, len(files) // 5)]
    for name in ("plots", "diagrams", "screenshots", "animations"):
        (ASSETS / name).mkdir(exist_ok=True, parents=True)
    charts(run)
    banner(checkpoint)
    anatomy()
    screenshots(run, checkpoint, early)
    with tempfile.TemporaryDirectory(dir=ASSETS) as tmp:
        for name, paths, w, h in [
            ("learning", [files[0], early, checkpoint], 990, 360),
            ("walking", [checkpoint], 640, 360),
        ]:
            out = Path(tmp) / f"{name}.gif"
            record(paths, out, fps=25, width=w, height=h, seconds=4, captions=True)
            out.replace(ASSETS / "animations" / out.name)
