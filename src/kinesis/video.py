import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

from .scene import View
from .session import Settings, trials


def font(size, bold=False):
    return ImageFont.truetype(
        str(
            Path(get_data_path())
            / "fonts/ttf"
            / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        ),
        size,
    )


def frames(paths, mode, fps, width, height, seconds, captions):
    group = trials(paths)
    views = [View(t) for t in group]
    settings = Settings()
    tile = width // len(group)
    label = font(max(12, min(height // 23, tile // 17)), True)
    with mj.Renderer(group[0].e.p.m, height, tile, max_geom=1400) as renderer:
        for i in range(round(seconds * fps)):
            image = Image.new("RGB", (width, height), "#0B0E12")
            for j, v in enumerate(views):
                t = v.t
                e = t.e
                while not t.done and e.count < round(i * 50 / fps):
                    if e.count == 100:
                        if mode == "push":
                            e.disturb(14)
                        elif mode == "physics":
                            e.p.configure(gravity=4)
                    t.tick(settings)
                v.cam.lookat[:2] = e.p.d.xpos[1, :2]
                v.cam.distance = max(3.55, 2.4 * height / tile)
                v.update(
                    5 if mode == "orbit" else 0, 0, True, range(6) if mode == "analysis" else ()
                )
                renderer.update_scene(e.p.d, camera=v.cam, scene_option=v.opt)
                v.decorate(renderer.scene, 0, True, range(6) if mode == "analysis" else ())
                part = Image.fromarray(renderer.render())
                if captions:
                    draw = ImageDraw.Draw(part)
                    draw.text((13, 10), f"PPO   /   {t.actor.steps:,}", font=label, fill="#68E5B2")
                    status = "STOP" if t.done else f"{e.count * 0.02:.2f} s"
                    draw.text(
                        (13, height - label.size - 14),
                        f"{status}    {e.speed:.2f} m/s",
                        font=label,
                        fill="white",
                    )
                image.paste(part, (tile * j, 0))
            yield image


def record(paths, output, mode="walk", fps=30, width=1920, height=1080, seconds=8, captions=False):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError("Укажите новое имя файла")
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
    ]
    if path.suffix == ".gif":
        args += [
            "-filter_complex",
            "split[a][b];[a]palettegen=max_colors=112[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
            "-loop",
            "0",
        ]
    else:
        args += [
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
        ]
    with subprocess.Popen([*args, str(path)], stdin=subprocess.PIPE) as proc:
        for frame in frames(paths, mode, fps, width, height, seconds, captions):
            proc.stdin.write(np.asarray(frame).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg завершился с ошибкой")
