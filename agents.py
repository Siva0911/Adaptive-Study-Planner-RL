"""Tabular TD control: Q-learning, SARSA, Expected SARSA, and Double Q-learning.

All four methods share the same environment stream, exploration schedule, and
visit-count step size, so differences come from the update target only.
"""

from dataclasses import dataclass
import math
import numpy as np
from study_env import StudyEnv

METHODS = ("qlearning", "sarsa", "expected_sarsa", "double_qlearning")


@dataclass(frozen=True)
class LearnerConfig:
    bins: int = 3
    alpha: float = 0.3
    alpha_floor: float = 0.01
    epsilon_final: float = 0.01
    decay_fraction: float = 0.85
    # None keeps fatigue on the same grid as knowledge (original layout).
    fatigue_bins: int | None = None

    # Check settings before the project starts using them.
    # Reject invalid ranges and non-finite values with clear error messages.
    def __post_init__(self):
        if self.bins not in (3, 5):
            raise ValueError("Use 3 proposal bins or 5 refinement bins")
        if self.fatigue_bins is not None and self.fatigue_bins not in (3, 4, 5, 6, 8):
            raise ValueError("fatigue_bins must be None or one of 3, 4, 5, 6, 8")
        values = [self.alpha, self.alpha_floor, self.epsilon_final, self.decay_fraction]
        for value in values:
            if not math.isfinite(value):
                raise ValueError("Hyperparameters must be finite")
        if (
            not 0 < self.alpha_floor <= self.alpha <= 1
            or not 0 <= self.epsilon_final <= 1
            or (not 0 < self.decay_fraction <= 1)
        ):
            raise ValueError("Invalid learner parameters")

    @property
    def effective_fatigue_bins(self):
        return self.bins if self.fatigue_bins is None else self.fatigue_bins


# Probability of each action under epsilon-greedy with ties split evenly.
# Used by Expected SARSA so its target matches the behaviour policy exactly.
def epsilon_greedy_probabilities(row, epsilon):
    probabilities = np.full(row.shape, epsilon / row.size)
    best = row == row.max()
    probabilities[best] += (1.0 - epsilon) / best.sum()
    return probabilities


# Learn a Q-table over many sessions with one of the METHODS.
# Select actions, update the chosen Q value, and record training statistics.
# Returns (q_table, learning_curves); Double Q returns the mean of its two tables.
def train(config, settings, method, seed, episodes):
    if method not in METHODS or episodes < 1:
        raise ValueError("Invalid training request")
    environment = StudyEnv(
        config, settings.bins, 10000 + seed, fatigue_bins=settings.fatigue_bins
    )
    random_generator = np.random.default_rng(seed)
    q_table = np.zeros((environment.encoder.size, 4))
    # Second table only for Double Q-learning (reduces maximisation bias).
    q_second = np.zeros_like(q_table) if method == "double_qlearning" else None
    visit_counts = np.zeros_like(q_table, dtype=np.int32)
    learning_curves = []
    recent_episodes = []

    def acting_row(state):
        if q_second is None:
            return q_table[state]
        return q_table[state] + q_second[state]

    # Choose an action using the current exploration probability.
    # Explore randomly or choose randomly among the highest-valued actions.
    def choose(state, exploration):
        if random_generator.random() < exploration:
            return int(random_generator.integers(4))
        row = acting_row(state)
        choices = np.flatnonzero(row == row.max())
        return int(choices[int(random_generator.integers(len(choices)))])

    for episode in range(episodes):
        epsilon = settings.epsilon_final + (1 - settings.epsilon_final) * max(
            0.0, 1 - episode / (episodes * settings.decay_fraction)
        )
        state = environment.reset()
        action = choose(state, epsilon)
        task_return = objective_return = shaped_return = 0.0
        for step in range(config.horizon):
            next_state, reward, done, info = environment.step(action)
            next_action = 0 if done else choose(next_state, epsilon)
            visit_counts[state, action] += 1
            alpha = max(
                settings.alpha_floor,
                settings.alpha / (1 + visit_counts[state, action] / 200) ** 0.6,
            )
            if method == "double_qlearning":
                # Randomly pick which table to update; the other evaluates.
                if random_generator.random() < 0.5:
                    update, evaluate_with = q_table, q_second
                else:
                    update, evaluate_with = q_second, q_table
                target = reward
                if not done:
                    row = update[next_state]
                    greedy = np.flatnonzero(row == row.max())
                    best = int(greedy[int(random_generator.integers(len(greedy)))])
                    target += config.gamma * evaluate_with[next_state, best]
                update[state, action] += alpha * (target - update[state, action])
            else:
                target = reward
                if not done:
                    row = q_table[next_state]
                    if method == "qlearning":
                        next_value = row.max()
                    elif method == "sarsa":
                        next_value = row[next_action]
                    else:  # expected_sarsa
                        next_value = float(
                            epsilon_greedy_probabilities(row, epsilon) @ row
                        )
                    target += config.gamma * next_value
                q_table[state, action] += alpha * (target - q_table[state, action])
            discount = config.gamma**step
            task_return += discount * info["task_reward"]
            objective_return += discount * info["objective_reward"]
            shaped_return += discount * reward
            state, action = (next_state, next_action)
            if done:
                break
        recent_episodes.append(
            (task_return, objective_return, shaped_return, float(info["burnout"]))
        )
        if (episode + 1) % 1000 == 0 or episode + 1 == episodes:
            values = np.mean(recent_episodes, axis=0)
            learning_curves.append(
                dict(
                    episode=episode + 1,
                    block_episodes=len(recent_episodes),
                    task_return=float(values[0]),
                    objective_return=float(values[1]),
                    shaped_return=float(values[2]),
                    burnout_rate=float(values[3]),
                    epsilon=epsilon,
                )
            )
            recent_episodes.clear()
    if q_second is not None:
        q_table = (q_table + q_second) / 2.0
    return (q_table, learning_curves)
