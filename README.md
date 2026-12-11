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
Train candidate agents for the selected TD learners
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

## Setup and Run

Use Python 3.12 for the closest match to the reported run. Open PowerShell in the repository folder, then create an environment and install the dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

These commands use the environment directly, so activation is not required. The reported run used Python 3.12.10 and NumPy 2.5.4; `requirements.txt` permits a range of package versions.

Check the installation with the tests and a short smoke run:

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run_project.py --profile smoke --output smoke_results
.\.venv\Scripts\python.exe check_results.py smoke_results
```

The smoke run checks the workflow with a small budget; it does not reproduce the main results. To run the full experiment, including matched comparisons and all pilots, use:

```powershell
.\.venv\Scripts\python.exe run_project.py --profile full --matched --no-skip-scenarios --methods qlearning,sarsa,expected_sarsa,double_qlearning --output final_results
.\.venv\Scripts\python.exe check_results.py final_results
.\.venv\Scripts\python.exe make_figures.py final_results images
```

Use a new output folder for each experiment. Command-line options override `project.config`; the full settings in this repository use ten main seeds and three pilot seeds. After completion, open `final_results/REPORT.md` for the findings and inspect the saved metrics, configurations, and comparisons. Figure generation writes PDF and PNG files to `images`.

The measured full run took about 146 minutes on the reported machine. Runtime varies with hardware. Running these commands generates new results; it does not download the report's saved run. Changes in package versions can also affect exact numerical reproduction.

## Experiments

The complete workflow includes:

- Validation-based parameter selection.
- Ten main training seeds with 40,000 episodes per learner per seed.
- Evaluation using 500 episodes per student type per seed.
- A matched-settings comparison of all selected learners.
- Sensitivity experiments for session length, reward shaping, fatigue penalties, burnout penalties, noise, and discounting.
- Mesh and Gaussian-quadrature refinement checks for the numerical reference.

## Result Summary

Held-out test students from the completed `four_learner_results_20261206_003332` run (10 seeds, 40,000 training episodes per learner, 500 evaluation episodes per student per seed). The ± values are approximate 95% interval half-widths across seed means.

| Method | Mean exam score | Burnout rate | Return relative to numerical reference |
|---|---:|---:|---:|
| Expected SARSA | 0.6632 ± 0.0080 | 0.11% | 89.77% ± 1.08 |
| SARSA | 0.6631 ± 0.0048 | 0.46% | 89.36% ± 1.11 |
| Q-learning | 0.6458 ± 0.0099 | 0.20% | 87.44% ± 1.36 |
| Double Q-learning | 0.6437 ± 0.0099 | 0.24% | 87.17% ± 1.44 |
| Threshold heuristic | 0.6922 ± 0.0006 | 0% observed | 93.98% ± 0.08 |
| Fixed schedule | 0.4839 | 25.00% | 36.88% |
| Numerical reference | 0.7300 | 0% observed | 99.12% |

Validation-based tuning selected three knowledge levels and six fatigue levels for all four learners. Their mean reference returns exceed the 85% research target, with population-average burnout below 0.5%. This does not guarantee the target or the same burnout rate for every seed or student type. In the earlier tuned two-learner run, both knowledge and fatigue used five levels: Q-learning reached 80.95% of reference return with 4.31% burnout, and SARSA reached 90.31% with 0.77% burnout. The separate matched comparison used three levels. The earlier and current tuned runs also differ in knowledge resolution, selected settings, and tuning search, so the change does not isolate fatigue resolution alone.

Paired test comparisons show no clear objective-return difference between SARSA and Q-learning (+0.015 ± 0.016), Expected SARSA and SARSA (+0.004 ± 0.011), or Double Q-learning and Q-learning (−0.002 ± 0.015). Their intervals include zero; this does not establish equivalence or an observed overestimation effect. The heuristic leads all four learners; for example, Expected SARSA minus heuristic is −0.030 ± 0.008. These exploratory intervals are not adjusted for multiple comparisons. Matched exploratory training favored SARSA on burnout (13.6% versus 15.6% for Q-learning), but training safety and final greedy-policy performance are separate outcomes.

The reference percentage measures **objective return relative to an approximate numerical planning value**. It is not classification accuracy or a percentage exam mark. The numerical reference is not a proven upper bound.

## Learners and observations

- `qlearning`, `sarsa`: the original two learners.
- `expected_sarsa`: uses the expected value of the next action under the ε-greedy behaviour policy. Same on-policy target as SARSA without the sampling noise of the next action.
- `double_qlearning`: uses two Q-tables to separate action selection from evaluation. The method is designed to reduce maximization bias; these experiments do not establish a clear return improvement over Q-learning.
- `fatigue_bins`: sets fatigue resolution separately from knowledge resolution. Tuning considers three or five knowledge levels with matching fatigue levels, or three knowledge levels with six fatigue levels. `None` makes fatigue resolution match `bins`.

Choose learners in `project.config` (`methods = ...`) or with `--methods qlearning,sarsa`. The command restricts the learner selection, but keeps the expanded tuning candidates, so it does not exactly reproduce the earlier experiment.

Full runs also include a matched-budget `control` pilot and an observation-only `no_practice_history` pilot, and they write `student_summary.csv`, `paired_comparisons.csv`, and `pilot_comparisons.csv`. Older result folders still load but don't have these files.

## Scope

This project studies reinforcement learning in a controlled, hand-designed simulator. Hidden student characteristics and compressed observations make the learning problem partially observable. The findings describe the simulated populations and do not establish effectiveness for real students.


