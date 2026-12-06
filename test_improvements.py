import unittest
from argparse import Namespace
from pathlib import Path
import numpy as np
from study_env import Config, ObservationEncoder, StudyEnv, TRAIN_TYPES
from agents import LearnerConfig, METHODS, epsilon_greedy_probabilities, train


class EncoderTests(unittest.TestCase):

    # Default fatigue grid must reproduce the original layout exactly.
    def test_default_fatigue_bins_match_original_layout(self):
        old = ObservationEncoder(20, 3)
        same = ObservationEncoder(20, 3, fatigue_bins=3)
        self.assertEqual(old.size, 3**3 * 21 * 3)
        for state in ((0.1, 0.2, 0.3), (0.9, 0.05, 0.99), (0.0, 0.0, 0.0)):
            self.assertEqual(old.encode(state, 7, 2), same.encode(state, 7, 2))

    # A finer fatigue grid separates fatigue levels the 3-bin view merges.
    def test_finer_fatigue_grid_is_injective_and_in_range(self):
        encoder = ObservationEncoder(8, 3, fatigue_bins=6)
        self.assertEqual(encoder.size, 3 * 3 * 6 * 9 * 3)
        rows = {
            encoder.encode((0.1, 0.1, f), 4, 0)
            for f in (0.05, 0.2, 0.4, 0.55, 0.7, 0.9)
        }
        self.assertEqual(len(rows), 6)
        coarse = ObservationEncoder(8, 3)
        self.assertEqual(
            coarse.encode((0.1, 0.1, 0.7), 4, 0), coarse.encode((0.1, 0.1, 0.9), 4, 0)
        )
        top = encoder.encode((0.99, 0.0, 0.999), 8, 2)
        self.assertLess(top, encoder.size)

    def test_environment_uses_fatigue_bins(self):
        env = StudyEnv(Config(horizon=8), bins=3, seed=1, fatigue_bins=6)
        observation = env.reset(TRAIN_TYPES[0])
        self.assertLess(observation, env.encoder.size)
        self.assertEqual(env.encoder.fatigue_bins, 6)


class LearnerTests(unittest.TestCase):

    def test_epsilon_greedy_probabilities_split_ties(self):
        p = epsilon_greedy_probabilities(np.array([1.0, 3.0, 3.0, 0.0]), 0.2)
        np.testing.assert_allclose(p, [0.05, 0.45, 0.45, 0.05])
        self.assertAlmostEqual(p.sum(), 1.0)
        greedy = epsilon_greedy_probabilities(np.array([0.0, 2.0, 1.0, 0.0]), 0.0)
        np.testing.assert_allclose(greedy, [0, 1, 0, 0])

    def test_all_methods_train_with_finite_tables(self):
        config = Config(horizon=8)
        for method in METHODS:
            for fatigue_bins in (None, 6):
                learner = LearnerConfig(fatigue_bins=fatigue_bins)
                q_table, curves = train(config, learner, method, 3, 60)
                rows = 3 * 3 * learner.effective_fatigue_bins * 9 * 3
                self.assertEqual(q_table.shape, (rows, 4), method)
                self.assertTrue(np.isfinite(q_table).all(), method)
                self.assertTrue(np.any(q_table), method)
                self.assertEqual(curves[-1]["episode"], 60)

    def test_training_is_reproducible(self):
        config = Config(horizon=8)
        for method in METHODS:
            first, _ = train(config, LearnerConfig(), method, 5, 40)
            second, _ = train(config, LearnerConfig(), method, 5, 40)
            np.testing.assert_array_equal(first, second)

    def test_invalid_fatigue_bins_rejected(self):
        with self.assertRaises(ValueError):
            LearnerConfig(fatigue_bins=7)
        with self.assertRaises(ValueError):
            train(Config(horizon=4), LearnerConfig(), "dqn", 0, 5)


class MethodSelectionTests(unittest.TestCase):

    def _arguments(self, methods):
        return Namespace(
            config=str(Path(__file__).with_name("project.config")),
            profile="smoke",
            output="unused",
            matched=False,
            skip_scenarios=True,
            methods=methods,
            episodes=None,
            seeds=None,
            eval_episodes=None,
            tuning_episodes=None,
            scenario_episodes=None,
            scenario_seeds=None,
            oracle_grid=None,
        )

    def test_methods_parse_and_validate(self):
        from run_project import read_settings

        settings, _ = read_settings(self._arguments("qlearning, sarsa"))
        self.assertEqual(settings.methods, ("qlearning", "sarsa"))
        settings, _ = read_settings(self._arguments(None))
        self.assertEqual(set(settings.methods), set(METHODS))
        with self.assertRaisesRegex(ValueError, "methods"):
            read_settings(self._arguments("qlearning,dqn"))


if __name__ == "__main__":
    unittest.main()
