"""Generate aggregate, per-student, paired, and controlled-pilot findings.
Read measured result tables, preserve reference caveats, and produce analysis outputs.
"""

from pathlib import Path
import argparse
import csv
import json
from statistics import mean
from evaluation import mean_ci

# All learners the pipeline can produce; absent ones are skipped everywhere.
LEARNERS = ("qlearning", "sarsa", "expected_sarsa", "double_qlearning")


# Read CSV data into a list of rows.
# Open the requested file and keep its column names with each row.
def read(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


# Write supplementary analysis rows with stable, readable CSV column names.
# Skip unavailable analyses instead of creating invented comparison values.
def write_analysis(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Compare the same student types and seeds between two measured conditions.
# Average type differences inside each seed, then calculate a paired seed interval.
def paired_difference(first, second, metric):
    first_values = {}
    second_values = {}
    for rows, values in ((first, first_values), (second, second_values)):
        for row in rows:
            key = (int(row["seed"]), float(row["mu"]), float(row["phi"]))
            if key in values:
                raise ValueError("Duplicate student/seed in paired comparison")
            values[key] = float(row[metric])
    if not first_values or set(first_values) != set(second_values):
        raise ValueError("Paired comparisons require the same student types and seeds")
    seed_means = []
    for seed in sorted({key[0] for key in first_values}):
        differences = [
            first_values[key] - second_values[key]
            for key in first_values
            if key[0] == seed
        ]
        seed_means.append(mean(differences))
    difference, interval = mean_ci(seed_means)
    return difference, interval, len(seed_means)


# Expose weak student types and activity choices hidden by population averages.
# Summarize each policy/type across seeds, including per-seed action proportions.
def student_summaries(rows):
    groups = {}
    for row in rows:
        key = (row["population"], row["method"], float(row["mu"]), float(row["phi"]))
        groups.setdefault(key, []).append(row)
    summaries = []
    for (population, method, learning_rate, fatigue_rate), group in sorted(
        groups.items()
    ):
        summary = dict(
            population=population,
            method=method,
            mu=learning_rate,
            phi=fatigue_rate,
            seeds=len(group),
        )
        for metric in (
            "exam_score",
            "burnout_rate",
            "objective_return",
            "reference_ratio",
        ):
            values = [float(row[metric]) for row in group if row[metric] != ""]
            if len(values) == len(group):
                summary[metric], summary[metric + "_ci95"] = mean_ci(values)
            else:
                summary[metric] = summary[metric + "_ci95"] = None
        for action in ("study", "review", "practice", "break"):
            fractions = []
            for row in group:
                total = sum(
                    int(row["count_" + name])
                    for name in ("study", "review", "practice", "break")
                )
                fractions.append(int(row["count_" + action]) / total)
            summary[action + "_fraction"] = mean(fractions)
        summaries.append(summary)
    return summaries


# Analyze per-type outcomes and paired comparisons of existing main methods.
# Keep tuned and matched comparisons distinct and avoid claims of universal superiority.
def main_analysis(root):
    rows = read(root / "metrics.csv")
    students = student_summaries(rows)
    write_analysis(root / "student_summary.csv", students)
    lines = [
        "",
        "## Per-student generalization",
        "",
        "Each row averages the same student type across training seeds. Activity fractions are averaged within seeds.",
        "",
        "| Population | Student (mu,phi) | Method | Exam score | Burnout % | Reference return % | Practice % |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in students:
        if row["population"] != "test" or row["method"] not in LEARNERS + (
            "heuristic",
        ):
            continue
        ratio = (
            f"{100*row['reference_ratio']:.2f}"
            if row["reference_ratio"] is not None
            else "unavailable"
        )
        lines.append(
            f"| test | ({row['mu']}, {row['phi']}) | {row['method']} | {row['exam_score']:.4f} | {100*row['burnout_rate']:.2f} | {ratio} | {100*row['practice_fraction']:.2f} |"
        )
    comparisons = []
    pairs = (
        ("sarsa", "qlearning"),
        ("expected_sarsa", "sarsa"),
        ("double_qlearning", "qlearning"),
        ("sarsa", "heuristic"),
        ("qlearning", "heuristic"),
        ("expected_sarsa", "heuristic"),
        ("double_qlearning", "heuristic"),
        ("sarsa_matched", "qlearning_matched"),
        ("expected_sarsa_matched", "sarsa_matched"),
        ("double_qlearning_matched", "qlearning_matched"),
    )
    for population in sorted({row["population"] for row in rows}):
        for first_method, second_method in pairs:
            first = [
                row
                for row in rows
                if row["population"] == population and row["method"] == first_method
            ]
            second = [
                row
                for row in rows
                if row["population"] == population and row["method"] == second_method
            ]
            if not first or not second:
                continue
            for metric in ("objective_return", "exam_score", "burnout_rate"):
                difference, interval, seeds = paired_difference(first, second, metric)
                comparisons.append(
                    dict(
                        population=population,
                        first_method=first_method,
                        second_method=second_method,
                        metric=metric,
                        seeds=seeds,
                        mean_difference=difference,
                        ci95=interval,
                    )
                )
    write_analysis(root / "paired_comparisons.csv", comparisons)
    lines += [
        "",
        "## Paired method comparisons",
        "",
        "Differences are first method minus second, paired by student type and seed. These exploratory intervals are not adjusted for multiple comparisons.",
        "Only matched methods isolate the algorithm under common hyperparameters. Positive objective-return differences favor the first method; intervals spanning zero do not establish a clear difference.",
        "",
        "| Population | First minus second | Objective difference | Approx. 95% interval |",
        "|---|---|---:|---:|",
    ]
    for row in comparisons:
        if row["metric"] != "objective_return":
            continue
        interval = row["ci95"]
        text = (
            f"{row['mean_difference']-interval:.5f} to {row['mean_difference']+interval:.5f}"
            if interval is not None
            else "unavailable"
        )
        lines.append(
            f"| {row['population']} | {row['first_method']} - {row['second_method']} | {row['mean_difference']:.5f} | {text} |"
        )
    lines += [
        "",
        "Compare the learned methods with the heuristic directly. A method reaching the 85% research target does not imply that it outperforms every baseline.",
    ]
    return lines


# Compare sensitivity pilots against a default run with matching budgets and seeds.
# For history hiding, require that observation access is the only configuration change.
def pilot_analysis(root):
    control = root / "scenarios" / "control"
    if not (control / "metrics.csv").exists():
        return [
            "",
            "## Controlled pilot comparisons",
            "",
            "No matched-budget control was recorded in this run. Rerun the updated full pipeline in a fresh output directory before attributing pilot differences to one changed setting.",
        ]
    control_config = json.loads((control / "config.json").read_text(encoding="utf-8"))
    control_rows = read(control / "metrics.csv")
    comparisons = []
    lines = [
        "",
        "## Controlled pilot comparisons",
        "",
        "Every difference below is scenario minus control using the same pilot seeds, training episodes, evaluation budgets, student types, and selected learner settings. Pilots remain preliminary because they use few seeds.",
        "The no_practice_history condition hides history but retains Practice actions, their consolidation, and the physical dynamics. It tests the value of this observation summary, not whether hidden student type was explicitly inferred.",
        "",
        "| Scenario | Population | Learner | Objective difference | Approx. 95% interval |",
        "|---|---|---|---:|---:|",
    ]
    if not control_config["config"].get("observe_practice_history", True):
        lines += [
            "",
            "The control already hides practice history; an additional history-hiding contrast is not applicable.",
        ]
    for path in sorted((root / "scenarios").glob("*/metrics.csv")):
        if path.parent == control:
            continue
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        for key in (
            "episodes",
            "seeds",
            "eval_episodes",
            "oracle_grid",
            "quadrature",
            "selected_learners",
            "populations",
        ):
            if config[key] != control_config[key]:
                raise ValueError(
                    f"Pilot {path.parent.name} does not match control: {key}"
                )
        changed = [
            key
            for key in config["config"]
            if config["config"][key] != control_config["config"].get(key)
        ]
        if path.parent.name == "no_practice_history" and (
            changed != ["observe_practice_history"]
            or not control_config["config"].get("observe_practice_history", True)
            or config["config"].get("observe_practice_history", True)
        ):
            raise ValueError("History ablation must change observation access only")
        rows = read(path)
        for population in sorted({row["population"] for row in rows}):
            for method in LEARNERS:
                first = [
                    row
                    for row in rows
                    if row["population"] == population and row["method"] == method
                ]
                second = [
                    row
                    for row in control_rows
                    if row["population"] == population and row["method"] == method
                ]
                if not first or not second:
                    continue
                for metric in ("objective_return", "exam_score", "burnout_rate"):
                    difference, interval, seeds = paired_difference(
                        first, second, metric
                    )
                    comparisons.append(
                        dict(
                            scenario=path.parent.name,
                            population=population,
                            method=method,
                            metric=metric,
                            seeds=seeds,
                            mean_difference=difference,
                            ci95=interval,
                            changed_config_fields=",".join(changed),
                        )
                    )
                    if metric == "objective_return":
                        text = (
                            f"{difference-interval:.5f} to {difference+interval:.5f}"
                            if interval is not None
                            else "unavailable"
                        )
                        lines.append(
                            f"| {path.parent.name} | {population} | {method} | {difference:.5f} | {text} |"
                        )
    write_analysis(root / "pilot_comparisons.csv", comparisons)
    return lines


# Build a report with aggregate, per-type, paired, and controlled-pilot evidence.
# Keep old result folders readable while clearly identifying missing new controls.
def generate(root):
    root = Path(root)
    summary = read(root / "summary.csv")
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    lines = [
        "# Continuous Study Planner: measured results",
        "",
        "Generated from this run directory. Knowledge and fatigue evolve continuously; only learner observations are discretized.",
        "",
        f"Run status: {protocol['status']}. Python {protocol['python']}; NumPy {protocol['numpy']}.",
        "",
        "## Main evaluation",
        "",
        "| Population | Method | Exam score (0-1) | Burnout % | Numerical-reference return % | Approx. 95% interval % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary:
        ratio = row["reference_ratio"]
        interval = row["reference_ratio_ci95"]
        if ratio:
            value = f"{100 * float(ratio):.2f}"
        else:
            value = "unavailable"
        if ratio and interval:
            interval = f"{100 * (float(ratio) - float(interval)):.2f} to {100 * (float(ratio) + float(interval)):.2f}"
        else:
            interval = "unavailable"
        lines.append(
            f"| {row['population']} | {row['method']} | {float(row['exam_score']):.4f} | {100 * float(row['burnout_rate']):.2f} | {value} | {interval} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- Reference ratios compare learner objective return with a known-type numerical planning estimate. The reference uses interpolation and Gaussian quadrature and is NOT a proven upper bound or an exact continuous-state optimum.",
        "- An 85% ratio is a research target, not classification accuracy, a guaranteed exam score, or a submission guarantee. Negative ratios are possible; ratios are unavailable when the reference value is nonpositive.",
        "- Raw task return awards final exam score at normal completion and a burnout penalty otherwise. Objective return additionally subtracts the configured fatigue penalty. Planning and evaluation use the same objective.",
        "- Approximate 95% Student-t intervals use independent seed means (normal approximation above 30 seeds). One-seed runs do not have seed-level intervals. Type results and action counts are in metrics.csv.",
        "- Test students are excluded from validation selection. Pilot scenarios use training/validation students only. Comparisons between separately tuned learners do not isolate on-policy versus off-policy effects; use the optional matched-settings methods and training curves for that question.",
        "- Burnout scores are zero, and burnout episodes remain in every average. Zero observed burnout is not evidence of zero true risk.",
        "",
        "## Numerical-reference checks",
        "",
        "| Validation student (mu,phi) | Grid | Quadrature points | Predicted value | Evaluated policy return | Burnout % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in read(root / "oracle_refinement.csv"):
        lines.append(
            f"| ({row['mu']}, {row['phi']}) | {row['grid']} | {row['quadrature']} | {float(row['predicted_reference']):.4f} | {float(row['evaluated_return']):.4f} | {100 * float(row['burnout_rate']):.2f} |"
        )
    lines += [
        "",
        "Inspect refinement differences before treating the reference ratio as precise. More mesh points improve resolution but do not remove all approximation error. The evaluated reference policy may differ from its interpolated predicted value.",
        "",
        "## Sensitivity pilots",
        "",
        "These runs transfer selected learner settings to new scenarios and use fewer seeds/episodes than the main run. They provide preliminary evidence rather than a fully powered comparison.",
        "",
        "| Scenario | Population | Learner | Exam score | Burnout % | Reference ratio % |",
        "|---|---|---|---:|---:|---:|",
    ]
    for path in sorted((root / "scenarios").glob("*/summary.csv")):
        for row in read(path):
            if row["method"] not in LEARNERS:
                continue
            if row["reference_ratio"]:
                ratio = f"{100 * float(row['reference_ratio']):.2f}"
            else:
                ratio = "unavailable"
            lines.append(
                f"| {path.parent.name} | {row['population']} | {row['method']} | {float(row['exam_score']):.4f} | {100 * float(row['burnout_rate']):.2f} | {ratio} |"
            )
    if not (root / "scenarios").exists():
        lines += ["", "No sensitivity pilots were executed in this run."]
    lines += main_analysis(root)
    lines += pilot_analysis(root)
    lines += [
        "",
        "## Scope",
        "",
        "This is a hand-designed student simulator. Continuous forgetting, Gaussian study noise, consolidation, fatigue, burnout, finite time, and hidden student types are implemented. Recent practice performance summarizes the latest three attempts. A small tabular observation does not make the hidden process fully observable. Real-student efficacy and DQN are outside this implementation.",
        "",
    ]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    plot(root, summary)


# Draw performance and training charts from saved result tables.
# Compare methods and show learning progress and burnout over time.
def plot(root, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    populations = list(dict.fromkeys((row["population"] for row in summary)))
    figure, axes = plt.subplots(
        len(populations), 3, figsize=(15, 4 * len(populations)), squeeze=False
    )
    for i, population in enumerate(populations):
        rows = [row for row in summary if row["population"] == population]
        for j, key in enumerate(("exam_score", "burnout_rate", "reference_ratio")):
            valid = [row for row in rows if row[key] != ""]
            axis = axes[i, j]
            values = np.array([float(row[key]) for row in valid])
            errors = np.array([float(row[key + "_ci95"] or 0.0) for row in valid])
            if key in ("exam_score", "burnout_rate"):
                lower = np.minimum(errors, np.maximum(0.0, values))
            else:
                lower = errors
            if key in ("exam_score", "burnout_rate"):
                upper = np.minimum(errors, np.maximum(0.0, 1 - values))
            else:
                upper = errors
            axis.bar(
                [row["method"] for row in valid],
                values,
                yerr=np.array([lower, upper]),
                capsize=3,
            )
            axis.set_title(population + ": " + key)
            axis.tick_params(axis="x", rotation=45)
            if key == "reference_ratio":
                axis.axhline(
                    0.85, color="red", linestyle="--", label="85% research target"
                )
                axis.legend()
    figure.tight_layout()
    figure.savefig(root / "comparison.png", dpi=150)
    plt.close(figure)
    curves = read(root / "learning_curves.csv")
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for method in sorted({row["method"] for row in curves}):
        episodes = sorted(
            {int(row["episode"]) for row in curves if row["method"] == method}
        )
        for axis, key in zip(axes, ("objective_return", "burnout_rate")):
            values = [
                np.mean(
                    [
                        float(row[key])
                        for row in curves
                        if row["method"] == method and int(row["episode"]) == ep
                    ]
                )
                for ep in episodes
            ]
            axis.plot(episodes, values, label=method)
            axis.set(xlabel="Training episodes", ylabel=key)
            axis.legend()
    figure.tight_layout()
    figure.savefig(root / "learning.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default="results")
    generate(Path(parser.parse_args().directory))
