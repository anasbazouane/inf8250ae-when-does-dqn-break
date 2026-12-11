# When Does DQN Break? — code (DQN, Double DQN, PQN, Deep SARSA)

INF8250AE, Polytechnique Montréal, fall 2026. Team: Mohamed Amine Moukhane, Edison Lu, Marcel Djossaba, Anas Bazouane.

* **Raw runs** (every `episodes.csv`, `evals.csv`, `summary.json`; 190 MB): `results.zip` attached to the [GitHub Release](../../releases). Unzip it at the root of this folder to get `results/`.
* **Tables and figures of the report:** `analysis/` (CSV tables with bootstrap CIs, heatmaps, curves).

Empirical study of DQN stability as a function of learning rate α, target-update scheme
Double DQN, and the
ε-greedy schedule, on CartPole-v1, Acrobot-v1 and LunarLander-v3.

```
dqn-stability/
├── configs.py       fixed hyperparameters, factor grids, stages, divergence criterion  <- FREEZE after pilot
├── train.py         one run: DQN / Double DQN, hard / soft target, metrics logging (--algo pqn -> pqn.py)
├── pqn.py           PQN (Parallelised Q-Network): no target network, no replay buffer, LayerNorm
├── sarsa.py         Deep SARSA extension: on-policy target (--sarsa 1), the `sarsa` stage
├── launch.py        runs a stage in parallel (resume, sharding, time estimates)
├── analyze.py       tables, bootstrap CIs, heatmaps, learning/bias curves (DQN, DDQN, PQN)
├── sarsa_extension/ analysis scripts and outputs of the Deep SARSA section (see section 6)
├── smoke_test.py    2-minute end-to-end check of the install
├── analysis/        tables (CSV) and figures used in the report
├── results_pilot/   raw pilot runs (pilot seeds 100-102, never used in the report)
├── analysis_pilot/  analysis of the pilot (example of every table and figure)
└── requirements.txt
```

---

## 1. Set up the environment (once per machine)

You need **Python 3.10–3.13**. No GPU needed: the networks are tiny and CPU is faster here.

**Linux / macOS**
```bash
git clone <your-repo-url> dqn-stability && cd dqn-stability    # or unzip the folder
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
pip install -r requirements.txt
```
Box2D (LunarLander) comes from the `box2d` package, which has prebuilt wheels for Python
3.10–3.13: nothing is compiled. Do **not** use `pip install gymnasium[box2d]` on Windows: it
tries to build `box2d-py` from source and fails without swig and the C++ Build Tools.
Use Python ≤ 3.13 (no prebuilt Box2D wheels for 3.14 yet).

**Tip:** the CUDA build of torch is large; for a CPU-only install use
`pip install torch --index-url https://download.pytorch.org/whl/cpu` before the requirements.

## 2. Check the install

```bash
python smoke_test.py
```
Expected: four `PASS` lines (CartPole, Acrobot, LunarLander, DQN and DDQN, hard and soft),
one `PASS` for determinism, then `ALL GOOD`. It takes 1–2 minutes.

## 3. Run a single experiment by hand

```bash
python train.py --env CartPole-v1 --lr 1e-3 --target hard --C 100 --seed 0
python train.py --env Acrobot-v1  --lr 3e-4 --target soft --tau 0.01 --double 1 --seed 0
```
Each eval line prints: greedy return, Q(s₀), the MC discounted return, max |Q| and ε.
Results go to `results/<env>/<algo>_lr.._target.._eps../seed<k>/`:

| file | content |
|---|---|
| `episodes.csv` | every training episode: step, return, length |
| `evals.csv` | every evaluation point: greedy return, Q(s₀), MC return, bias, max\|Q\|, loss |
| `summary.json` | full config + headline numbers (written last, so it marks the run as complete) |

## 4. Run the experiments (in priority order)

```bash
python launch.py --stage pilot --workers 4           # Step 2: pilot (pilot seeds 100-102 only)
python launch.py --stage hard --dry-run              # how many runs / hours?
python launch.py --stage hard   --workers 8          # H1, H2  (main result)
python launch.py --stage soft   --workers 8          # H3
python launch.py --stage double --workers 8          # H4
python launch.py --stage lunar  --workers 8          # dense reward: LunarLander (reduced grid)
python launch.py --stage nonstat --workers 8         # non-stationary: CartPole, gravity 9.8<->15 every 10k / 25k steps
python launch.py --stage sparse --workers 8          # sparse reward: FrozenLake 4x4 slippery, eps-frac 0.1 / 0.3
python launch.py --stage baseline --workers 8        # 1M-step long-run baseline, 1 config per env (TA feedback)
python launch.py --stage explore --workers 8         # edit the configs list in configs.py first!
python launch.py --stage pqn --workers 8             # PQN on CartPole, CartPole-NS, FrozenLake, LunarLander
python launch.py --stage mujoco_dqn mujoco_pqn --workers 8   # DQN and PQN on MuJoCo 
python launch.py --stage sarsa --workers 8           # Deep SARSA on the 24 cells of the report (220 runs, about 22 core-hours)
python analyze.py                                    # tables + figures for everything above
```

* `--workers`: number of parallel runs; use (number of CPU cores − 1).
* **Resume:** completed runs are skipped. Ctrl-C and relaunching is safe.
* **Splitting among teammates:** each person runs the same command with a different
  `--shard`, e.g. `--shard 0/3`, `--shard 1/3`, `--shard 2/3`. Then copy everyone's
  `results/` folders together (the folder names never collide).
* `--env CartPole-v1` restricts a stage to one environment.
* Long runs on a laptop: keep it plugged in and disable sleep, or use `nohup`/`tmux`.

## 5. Analyze

```bash
python analyze.py                  # reads results/, writes analysis/
```
Produces `analysis/report.md`, CSV tables (`runs.csv`, `configs.csv`, `h3_hard_vs_soft.csv`,
`h4_ddqn_vs_dqn.csv`, `explore.csv`) and figures in `analysis/figures/`:
heatmaps (final return, divergence rate, bias over the (α, target) grid; α × LayerNorm for
PQN), learning curves (`train_*` every 2k steps, `curves_*` greedy evaluation), bias curves,
max|Q| curves, `compare_pqn_dqn_*.png`, `baseline_1M.png`. All curve figures share one legend
under the panels. You can re-run it at any time on partial results.

The Deep SARSA comparison has its own scripts and outputs in `sarsa_extension/` (section 6).

## 6. Deep SARSA (extension)

Deep SARSA keeps everything of DQN (replay buffer, target network, network, optimizer,
budgets, exploration, seeds, Huber loss, metrics) and changes only the regression target:
`y = R + γ Q_target(X', A')` with `A'` drawn from the current ε-greedy policy, instead of
`max_a Q_target(X', a)`. It removes the max operator, the off-policy ingredient of the deadly
triad, to test whether the max is what makes the short target lags diverge. Everything
specific to it is in `sarsa.py`; the other files call it in one line each and behave exactly
as before with `--sarsa 0` (the default).

```bash
python train.py --env CartPole-v1 --lr 3e-4 --target hard --C 10 --sarsa 1 --seed 0
```
Everything else of the extension is kept in `sarsa_extension/`, out of the shared tree:

```bash
python sarsa_extension/analyze_sarsa.py   # -> sarsa_extension/analysis/h5_sarsa_vs_dqn.csv (one row per cell:
                                          #    final eval return with 95% bootstrap CI, divergence rate, median
                                          #    step of the explosion, max|Q|, bias) and h5_sarsa_runs.csv
python sarsa_extension/fig_sarsa.py       # -> sarsa_extension/analysis/figures/fig_sarsa_maxq.pdf
python sarsa_extension/table_sarsa.py     # -> sarsa_extension/analysis/tab_sarsa_vs_dqn.tex
```
The `sarsa` stage runs CartPole, CartPole-NS (gravity switch every 10k steps), LunarLander,
Acrobot and FrozenLake with α ∈ {3e-4, 3e-3}, C ∈ {10, 1000}, 10 seeds, and HumanoidStandup
with α ∈ {3e-4, 1e-3}, C ∈ {10, 1000}, 5 seeds: 220 runs, same budgets as the DQN runs
they are compared with.

