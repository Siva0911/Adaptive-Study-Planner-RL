"""Export report-ready learning and comparison figures from saved results.
Read actual policy metadata and available methods; share the report's seed intervals.
Usage: python make_figures.py new_results images
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evaluation import mean_ci

BLUE, ORANGE = "#2a78d6", "#eb6834"
GREEN, PURPLE = "#2e9e6b", "#8a5cc7"
LEARNER_PREFIXES = ("qlearning", "sarsa", "expected_sarsa", "double_qlearning")
INK, MUTED, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


# Read a saved CSV table while preserving its column names.
# Close the file after loading rows so repeated figure generation is safe.
def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


# Label methods using their recorded observation resolution, not assumed bin counts.
# Use embedded model settings for matched learners and omit unknown resolutions.
def method_labels(root):
    labels = {
        "fixed": "Fixed",
        "heuristic": "Heuristic",
        "random": "Random",
        "oracle": "Reference",
        "qlearning": "Q-learning",
        "sarsa": "SARSA",
        "expected_sarsa": "Expected SARSA",
        "double_qlearning": "Double Q-learning",
    }
    for base in ("qlearning", "sarsa", "expected_sarsa", "double_qlearning"):
        labels[base + "_matched"] = labels[base] + " (matched)"
    config_path = root / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.exists()
        else {}
    )
    for method in [m for m in labels if m.startswith(LEARNER_PREFIXES)]:
        learner = config.get("selected_learners", {}).get(method)
        if learner is None:
            policies = sorted(root.glob(method + "_seed*.npz"))
            if policies:
                with np.load(policies[0], allow_pickle=False) as policy:
                    learner = json.loads(str(policy["learner_json"]))
        if learner and learner.get("bins") is not None:
            labels[method] += f", {learner['bins']} bins"
            if learner.get("fatigue_bins"):
                labels[method] += f" ({learner['fatigue_bins']} fatigue)"
    return labels


# Plot recorded learning and burnout curves with intervals across independent seeds.
# Skip absent methods and leave one-seed uncertainty unavailable rather than inventing it.
def learning_figure(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(root / "learning_curves.csv")
    names = method_labels(root)
    styles = {
        "qlearning": (BLUE, "-"),
        "sarsa": (ORANGE, "-"),
        "expected_sarsa": (GREEN, "-"),
        "double_qlearning": (PURPLE, "-"),
        "qlearning_matched": (BLUE, "--"),
        "sarsa_matched": (ORANGE, "--"),
        "expected_sarsa_matched": (GREEN, "--"),
        "double_qlearning_matched": (PURPLE, "--"),
    }
    figure, axes = plt.subplots(2, 1, figsize=(5.0, 5.4), sharex=True)
    for axis, metric in zip(axes, ("objective_return", "burnout_rate")):
        for method, (color, line) in styles.items():
            selected = [row for row in rows if row["method"] == method]
            if not selected:
                continue
            episodes = sorted({int(row["episode"]) for row in selected})
            means, intervals = [], []
            scale = 100 if metric == "burnout_rate" else 1
            for episode in episodes:
                values = [
                    scale * float(row[metric])
                    for row in selected
                    if int(row["episode"]) == episode
                ]
                mean, interval = mean_ci(values)
                means.append(mean)
                intervals.append(interval)
            thousands = np.array(episodes) / 1000
            means = np.array(means)
            axis.plot(
                thousands,
                means,
                color=color,
                linestyle=line,
                linewidth=1.4,
                label=names[method],
            )
            if all(value is not None for value in intervals):
                half = np.array(intervals)
                axis.fill_between(
                    thousands,
                    means - half,
                    means + half,
                    color=color,
                    alpha=0.18,
                    linewidth=0,
                )
        axis.set_ylabel(
            "Training objective return"
            if metric == "objective_return"
            else "Training burnout (%)"
        )
        axis.grid(True, color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
    axes[1].set_xlabel(r"Training episodes ($\times 10^3$)")
    # One shared legend below both panels so it never covers the curves.
    handles, labels = axes[0].get_legend_handles_labels()
    figure.tight_layout()
    if handles:
        columns = 2 if len(handles) > 4 else 1
        rows = -(-len(handles) // columns)
        figure.subplots_adjust(bottom=0.08 + 0.04 * rows)
        figure.legend(
            handles,
            labels,
            loc="lower center",
            ncol=columns,
            frameon=False,
            fontsize=7,
        )
    figure.savefig(out / "learning.pdf")
    figure.savefig(out / "learning.png", dpi=200)
    plt.close(figure)


# Compare available populations and policies without assuming matched methods exist.
# Include negative returns and draw error bars only when seed intervals are recorded.
def comparison_figure(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(root / "summary.csv")
    table = {(row["population"], row["method"]): row for row in rows}
    order = (
        "fixed",
        "heuristic",
        "qlearning",
        "sarsa",
        "expected_sarsa",
        "double_qlearning",
        "qlearning_matched",
        "sarsa_matched",
        "expected_sarsa_matched",
        "double_qlearning_matched",
        "oracle",
        "random",
    )
    methods = [
        method for method in order if any(row["method"] == method for row in rows)
    ]
    populations = list(dict.fromkeys(row["population"] for row in rows))
    names = method_labels(root)
    width = 0.8 / max(1, len(populations))
    # Widen with the number of policies so labels stay readable.
    figure, axis = plt.subplots(figsize=(max(4.5, 0.6 * len(methods) + 1.5), 3.6))
    plotted = False
    for number, population in enumerate(populations):
        offset = (number - (len(populations) - 1) / 2) * width
        positions, means, intervals = [], [], []
        for index, method in enumerate(methods):
            row = table.get((population, method))
            if row is None or row["reference_ratio"] == "":
                continue
            positions.append(index + offset)
            means.append(100 * float(row["reference_ratio"]))
            intervals.append(
                100 * float(row["reference_ratio_ci95"])
                if row["reference_ratio_ci95"]
                else None
            )
        if not positions:
            continue
        plotted = True
        axis.bar(positions, means, width * 0.9, label=population)
        known = [
            index for index, interval in enumerate(intervals) if interval is not None
        ]
        if known:
            axis.errorbar(
                [positions[i] for i in known],
                [means[i] for i in known],
                yerr=[intervals[i] for i in known],
                fmt="none",
                capsize=2,
                elinewidth=0.8,
                ecolor=INK,
            )
    axis.axhline(
        85, color=MUTED, linestyle=":", linewidth=1, label="85% research target"
    )
    axis.set_xticks(
        range(len(methods)),
        [names.get(method, method) for method in methods],
        rotation=45,
        ha="right",
    )
    axis.set_ylabel("Reference return (%)")
    axis.set_xlabel("Policy")
    axis.grid(True, axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    if not plotted:
        axis.text(
            0.5,
            0.5,
            "Reference ratios unavailable",
            transform=axis.transAxes,
            ha="center",
        )
    axis.legend(
        frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8
    )
    figure.tight_layout()
    figure.savefig(out / "comparison.pdf")
    figure.savefig(out / "comparison.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "new_results")
    output = Path(sys.argv[2] if len(sys.argv) > 2 else "images")
    learning_figure(results, output)
    comparison_figure(results, output)
    print(f"Wrote figures to {output}")
