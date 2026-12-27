"""Render the LaTeX source in README for clients without math support."""

import re
from pathlib import Path

from matplotlib.figure import Figure


def main():
    source = Path("README.md").read_text()
    formulas = re.findall(r"```math\n([^\n]+)\n```", source)
    labels = ["DYNAMICS", "JOINT CONTROL", "REWARD", "PPO OBJECTIVE", "MOTION METRICS"]
    fig = Figure(figsize=(11, 4.7), facecolor="#111921")
    for i, (label, expr) in enumerate(zip(labels, formulas, strict=True)):
        y = 0.9 - i * 0.20
        expr = expr.replace(r"\mathbb E", r"\mathbb{E}")
        fig.text(0.035, y, label, va="center", color="#68E5B2", fontsize=11, weight="bold")
        fig.text(0.265, y, "$" + expr + "$", va="center", color="#EEF3F8", fontsize=16)
    fig.savefig("docs/assets/diagrams/equations.png", dpi=155)


if __name__ == "__main__":
    main()
