"""Test observation-only ablation, controlled pilots, paired analysis, and plots.
Exercise the added research checks without requiring a long training experiment.
"""

import csv
import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import numpy as np
from study_env import Config, StudyEnv, TRAIN_TYPES
from evaluation import mean_ci
from make_figures import method_labels, learning_figure, comparison_figure
from report_results import paired_difference, student_summaries, pilot_analysis
from run_project import SCENARIOS


class ResearchUpdateTests(unittest.TestCase):
    # Confirm that hiding practice history leaves the underlying experiment intact.
    # Run identical actions and noise, comparing states, rewards, and termination.
    def test_history_hiding_changes_observation_only(self):
        visible = StudyEnv(Config(), seed=71)
        hidden = StudyEnv(Config(observe_practice_history=False), seed=71)
        visible.reset(TRAIN_TYPES[0])
        hidden.reset(TRAIN_TYPES[0])
        saw_practice = False
        for action in (0, 2, 3, 0, 2, 3, 1, 2):
            visible_result = visible.step(action)
            hidden_result = hidden.step(action)
            self.assertEqual(visible.state, hidden.state)
            self.assertEqual(visible_result[1:], hidden_result[1:])
            self.assertEqual(hidden_result[0] % 3, 0)
            if action == 2:
                saw_practice = True
                self.assertNotEqual(visible_result[0] % 3, 0)
                self.assertEqual(hidden.history, 0)
        self.assertTrue(saw_practice)

    # Verify Student-t uncertainty for an unsupported seed count from the old helper.
    # Also require an unavailable interval for one seed and reject empty input.
    def test_shared_intervals_cover_four_and_one_seed(self):
        values = [1.0, 2.0, 3.0, 4.0]
        average, interval = mean_ci(values)
        self.assertEqual(average, 2.5)
        self.assertAlmostEqual(interval, 3.182 * np.std(values, ddof=1) / 2)
        self.assertEqual(mean_ci([0.4]), (0.4, None))
        with self.assertRaises(ValueError):
            mean_ci([])

    # Check that figure labels follow stored settings rather than assumed bins.
    # Leave resolution unspecified when a matched policy has no saved metadata.
    def test_figure_labels_use_actual_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            settings = {"selected_learners": {"qlearning": {"bins": 3}}}
            (root / "config.json").write_text(json.dumps(settings))
            labels = method_labels(root)
            self.assertIn("3 bins", labels["qlearning"])
            self.assertNotIn("5 bins", labels["qlearning"])
            self.assertNotIn("bins", labels["qlearning_matched"])

    # Exercise figure exports for a single-seed run without matched learners.
    # Include a negative random-policy return and absent confidence intervals.
    def test_figures_accept_missing_methods_and_intervals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with (root / "summary.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "population",
                        "method",
                        "reference_ratio",
                        "reference_ratio_ci95",
                    ),
                )
                writer.writeheader()
                for method, value in (
                    ("qlearning", 0.8),
                    ("sarsa", 0.9),
                    ("random", -0.5),
                ):
                    writer.writerow(
                        dict(
                            population="test",
                            method=method,
                            reference_ratio=value,
                            reference_ratio_ci95="",
                        )
                    )
            with (root / "learning_curves.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "method",
                        "episode",
                        "objective_return",
                        "burnout_rate",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    dict(
                        method="qlearning",
                        episode=1000,
                        objective_return=0.4,
                        burnout_rate=0.1,
                    )
                )
            learning_figure(root, root / "images")
            comparison_figure(root, root / "images")
            for name in (
                "learning.pdf",
                "learning.png",
                "comparison.pdf",
                "comparison.png",
            ):
                self.assertGreater((root / "images" / name).stat().st_size, 0)

    # Check equal weighting of student differences inside each training seed.
    # Compare the paired mean with a manually calculated two-seed example.
    def test_paired_analysis_uses_seed_level_type_averages(self):
        first, second = [], []
        for seed in (0, 1):
            for index in (0, 1):
                common = dict(seed=seed, mu=0.2 + index / 10, phi=0.1)
                first.append(
                    dict(common, objective_return=0.2 + 0.1 * seed + 0.2 * index)
                )
                second.append(dict(common, objective_return=0.1 + 0.2 * index))
        difference, interval, seeds = paired_difference(
            first, second, "objective_return"
        )
        self.assertEqual(seeds, 2)
        self.assertAlmostEqual(difference, 0.15)
        self.assertAlmostEqual(interval, 12.706 * 0.05)

    # Prevent unmatched or duplicate student/seed records from producing intervals.
    # Require the paired-analysis helper to report incomplete comparisons clearly.
    def test_paired_analysis_rejects_incomplete_pairs(self):
        row = dict(seed=0, mu=0.2, phi=0.1, objective_return=0.5)
        with self.assertRaises(ValueError):
            paired_difference([row], [], "objective_return")
        with self.assertRaises(ValueError):
            paired_difference([row, row], [row], "objective_return")

    # Confirm that per-student action percentages are averaged fairly across seeds.
    # Check both the outcome mean and a known study-action fraction.
    def test_student_summary_includes_action_proportions(self):
        rows = []
        for seed, studies in ((0, 2), (1, 4)):
            rows.append(
                dict(
                    population="test",
                    method="sarsa",
                    seed=seed,
                    mu=0.2,
                    phi=0.1,
                    exam_score=0.6 + 0.2 * seed,
                    burnout_rate=0.0,
                    objective_return=0.6 + 0.2 * seed,
                    reference_ratio=0.8 + 0.1 * seed,
                    count_study=studies,
                    count_review=2,
                    count_practice=1,
                    count_break=7 - studies,
                )
            )
        summary = student_summaries(rows)[0]
        self.assertAlmostEqual(summary["exam_score"], 0.7)
        self.assertAlmostEqual(summary["study_fraction"], 0.3)
        self.assertAlmostEqual(
            sum(
                summary[name + "_fraction"]
                for name in ("study", "review", "practice", "break")
            ),
            1.0,
        )

    # Keep older completed result folders usable without claiming new experiments ran.
    # Require a clear missing-control message when no control measurements exist.
    def test_old_results_explain_missing_control(self):
        with tempfile.TemporaryDirectory() as folder:
            lines = pilot_analysis(Path(folder))
            self.assertIn("No matched-budget control", "\n".join(lines))

    # Ensure the default pilot and history-hiding comparison are explicitly scheduled.
    # Check that history hiding changes no physical parameter in its scenario definition.
    def test_scenarios_include_control_and_observation_ablation(self):
        self.assertEqual(SCENARIOS["control"], {})
        self.assertEqual(
            SCENARIOS["no_practice_history"], {"observe_practice_history": False}
        )

    # Reject pilot comparisons that change budgets or extra physical parameters.
    # Use invalid saved configurations to exercise both control-validation guards.
    def test_pilot_analysis_rejects_mismatched_controls(self):
        for condition in ("budget", "history_physics"):
            with self.subTest(
                condition=condition
            ), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                control = root / "scenarios" / "control"
                scenario = (
                    root
                    / "scenarios"
                    / ("sparse" if condition == "budget" else "no_practice_history")
                )
                control.mkdir(parents=True)
                scenario.mkdir()
                settings = dict(
                    episodes=10,
                    seeds=2,
                    eval_episodes=10,
                    oracle_grid=4,
                    quadrature=7,
                    selected_learners={},
                    populations={"training": [[0.2, 0.1]]},
                    config=asdict(Config()),
                )
                (control / "config.json").write_text(json.dumps(settings))
                if condition == "budget":
                    settings["episodes"] = 20
                else:
                    settings["config"]["observe_practice_history"] = False
                    settings["config"]["noise_std"] = 0.1
                (scenario / "config.json").write_text(json.dumps(settings))
                for directory in (control, scenario):
                    (directory / "metrics.csv").write_text(
                        "seed,mu,phi,population,method\n"
                    )
                with self.assertRaises(ValueError):
                    pilot_analysis(root)


if __name__ == "__main__":
    unittest.main()
