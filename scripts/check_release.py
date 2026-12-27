"""Check tracked files, local Markdown references and exported demo assets."""

import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")) - {""}
    root = Path.cwd()
    secrets = re.compile(
        rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[A-Z0-9]{16}|/Users/[A-Za-z0-9._-]+/)"
    )
    links = images = 0
    for name in sorted(tracked):
        file = Path(name)
        assert not file.is_symlink() and file.stat().st_size < 5_000_000, name
        assert not secrets.search(file.read_bytes()), name
        if file.suffix in (".gif", ".png"):
            with Image.open(file) as im:
                if file.suffix == ".gif":
                    assert im.n_frames >= 2
                    im.seek(im.n_frames - 1)
                im.load()
                images += 1
        if file.suffix == ".npz":
            with np.load(file, allow_pickle=False) as data:
                assert all(k == "config" or np.isfinite(data[k]).all() for k in data.files)
                assert not secrets.search(str(data["config"]).encode())
        if file.suffix != ".md":
            continue
        content = file.read_text()
        for link in re.findall(r"\]\(([^)]+)\)", content):
            if link.startswith("https://"):
                continue
            if link.startswith("#"):
                assert f'id="{link[1:]}"' in content, link
            else:
                target = (file.parent / link).resolve().relative_to(root).as_posix()
                assert target in tracked or any(s.startswith(target + "/") for s in tracked), (
                    name,
                    target,
                )
            links += 1
    print(len(tracked), "tracked files,", links, "local links,", images, "images")


if __name__ == "__main__":
    main()
