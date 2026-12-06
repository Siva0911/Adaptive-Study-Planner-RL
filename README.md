# Adaptive Study Planner Using Reinforcement Learning

This project uses reinforcement learning to plan a simulated student’s study session. At each step, an agent chooses whether to **Study, Review, Practice, or take a Break**, balancing learning progress against forgetting, fatigue, and limited time.

The project compares **Q-learning**, **SARSA**, **Expected SARSA**, and **Double Q-learning** with random actions, fixed schedules, threshold-based rules, and a known-type numerical planning reference.

## How the Environment Works

Each study session tracks:

- **New knowledge:** recently learned material that gradually decays.
- **Consolidated knowledge:** retained material strengthened through review and practice.
- **Fatigue:** increases during learning activities and decreases during breaks.
- **Remaining time:** every activity consumes one step.
- **Recent practice performance:** summarizes the latest three practice attempts.

Students have different learning and fatigue rates, which remain hidden from the agent. Physical knowledge and fatigue values evolve continuously; only the agent’s observations are divided into bins.

A session ends when time runs out or fatigue reaches the burnout threshold. The final exam score is:

```text
Exam score = Consolidated knowledge + ρ × New knowledge
```

Burnout receives a negative reward and contributes zero to the reported exam-score average.

## Code Flow

```text
Load project.config
        ↓
Create the continuous student environment
        ↓
Train candidate Q-learning and SARSA agents
        ↓
Select settings using validation students
        ↓
Train the selected agents across multiple seeds
        ↓
Evaluate agents and baselines on training and held-out students
        ↓
Run sensitivity experiments and numerical-reference checks
        ↓
Generate metrics, charts, trained policies, and a report
```

Final test students are excluded from parameter selection.

## Main Files

| File | Purpose |
|---|---|
| `study_env.py` | Student dynamics, observations, rewards, forgetting, and burnout |
| `agents.py` | Q-learning, SARSA, Expected SARSA, and Double Q-learning training |
| `oracle.py` | Approximate planning reference with known student characteristics |
| `evaluation.py` | Baselines, policy evaluation, and statistical summaries |
| `run_project.py` | Configuration, tuning, training, and experiment workflow |
| `report_results.py` | Generated findings and charts |
| `check_results.py` | Saved-result completeness and consistency checks |
| `demo.py` | Displays a session using a trained policy |
| `test_main.py` | Training and configuration tests |
| `test_environment.py` | Student-environment tests |
| `test_analysis.py` | Numerical-planning and evaluation tests |
| `test_improvements.py` | Fatigue-grid encoder, new learners, and method-selection tests |
| `project.config` | Experiment budgets and environment settings |

## Experiments

The complete workflow includes:

- Validation-based parameter selection.
- Ten main training seeds with 40,000 episodes per learner per seed.
- Evaluation using 500 episodes per student type per seed.
- A matched-settings Q-learning/SARSA comparison.
- Sensitivity experiments for session length, reward shaping, fatigue penalties, burnout penalties, noise, and discounting.
- Mesh and Gaussian-quadrature refinement checks for the numerical reference.

## Result Summary

Held-out test students from the full run (10 seeds, 40,000 training episodes per learner, 500 evaluation episodes per student per seed). ± is an approximate 95% interval across seeds.

| Method | Mean exam score | Burnout rate | Return relative to numerical reference |
|---|---:|---:|---:|
| Expected SARSA | 0.6632 ± 0.0080 | 0.12% | 89.77% ± 1.08 |
| SARSA | 0.6631 ± 0.0048 | 0.47% | 89.36% ± 1.11 |
| Q-learning | 0.6458 ± 0.0099 | 0.20% | 87.44% ± 1.36 |
| Double Q-learning | 0.6437 ± 0.0099 | 0.24% | 87.17% ± 1.44 |
| Threshold heuristic | 0.6922 ± 0.0006 | 0% observed | 93.98% ± 0.08 |
| Fixed schedule | 0.4839 | 25.00% | 36.88% |
| Numerical reference | 0.7300 | 0% observed | 99.12% |

Validation-based tuning picked the 6-level fatigue grid for all four learners. With it, all four reach the 85% reference target and burn out less than 0.5% of the time. In the original two-learner run with 3 fatigue levels, Q-learning reached 80.95% with 4.31% burnout and SARSA reached 90.31% with 0.77% burnout. So the finer grid mainly fixed Q-learning's burnout.

Paired by student type and seed on the test students, the on-policy methods scored higher than Q-learning, though the 95% intervals overlap zero (SARSA − Q-learning: +0.015 ± 0.016). Expected SARSA and SARSA were tied (+0.004 ± 0.011). Double Q-learning did not improve on Q-learning (−0.002 ± 0.015). The threshold heuristic still beat every learner (Expected SARSA − heuristic: −0.030 ± 0.008).

The reference percentage measures **objective return relative to an approximate numerical planning value**. It is not classification accuracy or a percentage exam mark. The numerical reference is not a proven upper bound.

## Learners and observations

- `qlearning`, `sarsa`: the original two learners.
- `expected_sarsa`: uses the expected value of the next action under the ε-greedy behaviour policy. Same on-policy target as SARSA without the sampling noise of the next action.
- `double_qlearning`: two Q-tables, one picks the greedy action and the other scores it, which reduces Q-learning's overestimation.
- `fatigue_bins`: an optional finer fatigue grid in the observation (knowledge stays at `bins` levels). Burnout depends on fatigue, and the tuned heuristic already sees a 5-level grid, so the learners get the same choice during tuning. `None` keeps the original layout.

Choose learners in `project.config` (`methods = ...`) or with `--methods qlearning,sarsa`; the latter reproduces the original study.

Full runs also include a matched-budget `control` pilot and an observation-only `no_practice_history` pilot, and they write `student_summary.csv`, `paired_comparisons.csv`, and `pilot_comparisons.csv`. Older result folders still load but don't have these files.

## Scope

This project studies reinforcement learning in a controlled, hand-designed simulator. Hidden student characteristics and compressed observations make the learning problem partially observable. The findings describe the simulated populations and do not establish effectiveness for real students.

Analysis update: New full runs also include a matched-budget `control` pilot and
an observation-only `no_practice_history` pilot. Reports add `student_summary.csv`,
`paired_comparisons.csv`, and `pilot_comparisons.csv` when available. Existing runs
remain readable but lack these new pilot measurements; use a fresh output folder
for a complete rerun. Figure labels now use saved settings and support runs with
no matched learners or only one seed.
