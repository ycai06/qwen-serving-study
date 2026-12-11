"""Rebuild the static report figures using matplotlib."""

from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from analysis import load_rows
from report import ARCHIVE, ARMS, ROOT, load

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": "#0D0D0D",
        "axes.facecolor": "#0D0D0D",
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "#BDBDBD",
        "ytick.color": "white",
        "axes.edgecolor": "#303030",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
    }
)


def checkpoint_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.95, bottom=0.22, top=0.70, wspace=0.15)
    fig.text(0.035, 0.895, "Where should the server save its progress?", size=20, weight="bold")
    fig.text(
        0.035,
        0.81,
        "Median input tokens processed on the follow-up    /    Qwen4-35B-A3B   •   RTX 5080",
        size=11,
        color="#BDBDBD",
    )
    for ax, kind, label in zip(
        axes,
        ["suffix", "medium"],
        ["Only the question changes", "An earlier line also changes"],
        strict=True,
    ):
        ax.set_title(label, loc="left", weight="bold", color="white", fontsize=12, pad=12)
        ax.set_xlim(0, 800)
        ax.xaxis.set_major_locator(MultipleLocator(200))
        ax.grid(axis="x", color="#303030")
        ax.tick_params(length=0, pad=8)
        for i, arm in enumerate(ARMS):
            values = [
                r["follow"]["timings"]["prompt_n"]
                for r in rows
                if r["arm"] == arm and r["kind"] == kind
            ]
            v = median(values)
            color = "white" if arm == "extra-512" else "#878787"
            ax.barh(i, v, height=0.48, color=color)
            ax.text(v + 13, i, f"{v:g}", va="center", size=10, fontfamily="DejaVu Sans Mono")
        ax.set_yticks(
            range(5), ["Stock · 512", "Stock · 256", "Stock · 128", "Move · 512", "Add · 512"]
        )
    axes[0].invert_yaxis()
    fig.text(
        0.035,
        0.061,
        "Numbers beside each policy are microbatch sizes.   Left: 8 matched cases per policy.   Right: 6 per policy.",
        color="#BDBDBD",
        size=10,
    )
    fig.savefig(ROOT / "docs/checkpoint-positions.png", dpi=165)
    plt.close(fig)


def layout_plot(rows):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.72, wspace=0.12)
    fig.text(0.035, 0.88, "Follow-up latency with a changing request ID", size=19, weight="bold")
    fig.text(
        0.035,
        0.79,
        "Each line connects two measurements of the same question. Labels show medians.",
        color="#BDBDBD",
    )
    for ax, size in zip(axes, (48, 96, 192), strict=True):
        group = [r["pair"] for r in rows if r["size"] == size]
        data = [[p["False"]["seconds"], p["True"]["seconds"]] for p in group]
        for pair in data:
            ax.plot([0, 1], pair, color="#BDBDBD", alpha=0.065, lw=0.7)
        mids = [median(xs) for xs in zip(*data, strict=True)]
        ax.plot([0, 1], mids, color="white", lw=2, marker="o", ms=4)
        for i, value in enumerate(mids):
            ax.text(
                i,
                value + 0.33,
                f"{value:.2f}s",
                ha="center",
                size=11,
                fontweight="bold",
                bbox=dict(facecolor="#0D0D0D", edgecolor="none", pad=1.3),
            )
        ax.set_xticks([0, 1], ["ID first", "ID last"])
        ax.set_xlim(-0.27, 1.27)
        ax.set_ylim(0, max(4.6, max(max(p) for p in data) + 0.1))
        ax.grid(axis="y", color="#303030")
        ax.tick_params(length=0, pad=6)
        ax.set_xlabel(f"{size} functions   /   {len(group)} pairs", labelpad=12, weight="bold")
    axes[0].set_ylabel("Seconds")
    fig.savefig(ROOT / "docs/layout-latency.png", dpi=165)
    plt.close(fig)


def session_plot():
    import json

    from diagnostics import session_curves
    from session_probe import SEEDS

    sessions = [json.loads(line) for line in (ARCHIVE / "sessions.jsonl").read_text().splitlines()]
    curves = session_curves(sessions)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.22, top=0.69)
    fig.text(0.035, 0.875, "When does the extra checkpoint pay off?", size=20, weight="bold")
    fig.text(
        0.035,
        0.79,
        "Cumulative time saved versus the default, including the first request. Each line is one file.",
        color="#BDBDBD",
    )
    ax.axhline(0, color="#BDBDBD", linestyle="--", linewidth=1)
    for seed in SEEDS:
        saving = [
            a - b for a, b in zip(curves["stock-512", seed], curves["extra-512", seed], strict=True)
        ]
        ax.plot(range(7), saving, color="#BDBDBD", lw=1.6, marker="o", markersize=4)
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(-0.61, 1.31)
    ax.set_yticks([-0.5, 0, 0.5, 1], ["−0.5 s", "0 s", "+0.5 s", "+1.0 s"])
    ax.set_xticks(range(7), ["Initial request", "1", "2", "3", "4", "5", "6"])
    ax.set_xlabel("Follow-up questions about the same file", labelpad=13)
    ax.grid(axis="y", color="#303030")
    ax.tick_params(length=0, pad=9)
    ax.annotate(
        "Ahead on all four files",
        xy=(3, 0.36),
        xytext=(2.95, 0.99),
        ha="center",
        size=11,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color="white"),
    )
    fig.savefig(ROOT / "docs/session-savings.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    session_plot()
    layout_plot(load_rows())
    checkpoint_plot(load(ARCHIVE))
