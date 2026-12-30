"""Draw the README figures from results/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "docs"
STYLE = {
    "full": ("abstain-router (set-aware none)", "#1f6f8b", "-"),
    "scores": ("score-only none head", "#b4531a", (0, (5, 1))),
    "constant": ("fine-tuned, constant none", "#8a6bb8", "--"),
    "off": ("fine-tuned, no none + threshold", "#c98a1b", "-."),
    "llm": ("Qwen2.5-1.5B-Instruct", "#4f7d3a", ":"),
    "zero_shot": ("MiniLM zero-shot + threshold", "#8b98a0", (0, (1, 1))),
}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8b98a0", "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e6ebee"})


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    data = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    raw = np.load(RESULTS / "predictions.npz")
    methods = [m for m in STYLE if m in data["methods"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, name, title in zip(axes, ("unseen_random", "unseen_hard"),
                               ("Random candidates", "Hard candidates (nearest tools)"), strict=True):
        for y, m in enumerate(reversed(methods)):
            values = [100 * r["test"][name]["accuracy"] for r in data["methods"][m]]
            ax.barh(y, np.mean(values), color=STYLE[m][1], height=0.62)
            ax.scatter(values, [y] * len(values), color="#1b2a33", s=10, zorder=3)
            ax.text(max(values) + 1, y, f"{np.mean(values):.1f}", va="center")
        ax.set(title=title, xlim=(0, 108), xlabel="Accuracy (%)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(methods)), [STYLE[m][0] for m in reversed(methods)])
    save(fig, "accuracy.png")

    from common import setup  # heavy import, only needed for the episode groups
    groups = np.array([e.group for e in setup()["test"]])
    unseen = np.char.startswith(groups, "unseen")
    gold = raw["gold"][unseen]
    grid = np.linspace(0.02, 1, 99)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in methods:
        curves = []
        for run in data["methods"][m]:
            choice, conf = (raw[f"{m}|{run['seed']}|{k}"][unseen] for k in ("choice", "conf"))
            order = np.argsort(-conf, kind="stable")
            wrong = choice[order] != gold[order]
            n = np.arange(1, len(wrong) + 1)
            curves.append(np.interp(grid, n / len(wrong), np.cumsum(wrong) / n))
        label, color, line = STYLE[m]
        axes[0].plot(100 * grid, 100 * np.mean(curves, 0), color=color, ls=line, lw=2, label=label)
        if m in data["sizes"]:
            ks = sorted(map(int, data["sizes"][m]))
            means = [100 * np.mean(data["sizes"][m][str(k)]) for k in ks]
            axes[1].plot(ks, means, color=color, ls=line, lw=2, marker="o", ms=4)
    axes[0].axvline(50, color="#8b98a0", lw=1)
    axes[0].text(51, axes[0].get_ylim()[1] * 0.93, "half of the requests\nhave no valid tool",
                 fontsize=9, color="#5a6b75", va="top")
    axes[0].set(title="Errors when only confident answers are kept",
                xlabel="Requests sent to a tool (%)", ylabel="Wrong tool calls (%)")
    axes[1].set(title="Effect of the number of tools", xlabel="Number of candidate tools",
                ylabel="Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, -0.01), ncols=3, frameon=False)
    save(fig, "curves.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    main()
