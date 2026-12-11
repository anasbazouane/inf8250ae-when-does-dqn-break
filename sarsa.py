"""
Deep SARSA: DQN with the on-policy target.

DQN bootstraps on the best action of the target network,
    y = R + gamma * max_a Q_target(X', a).
Deep SARSA bootstraps on the action the current eps-greedy policy would take,
    y = R + gamma * Q_target(X', A'),  A' ~ eps-greedy(Q_target(X', .)),
so the max operator is removed and everything else (replay buffer, network,
optimizer, budgets, exploration, seeds, metrics) stays as in DQN.

Enabled with --sarsa 1. The `sarsa` stage runs the six tasks of the report at
C in {10, 1000} with two learning rates each, same seeds and budgets as DQN.
"""

import torch

ALGO = "sarsa"          # label used in run names, tables and figures
LRS = [3e-4, 3e-3]      # learning rates of the sarsa stage (classic tasks)
HARD_C = [10, 1000]     # hard-update periods of the sarsa stage
CLASSIC_ENVS = ["CartPole-v1", "Acrobot-v1", "FrozenLake-v1", "LunarLander-v3"]
NONSTAT_SWITCH = 10_000  # CartPole-NS variant shown in the report
MUJOCO_ENVS = ["HumanoidStandup-v5"]
GRID_EPS_FRAC = 0.1     # eps_frac of the main grid (eps_decay_steps / budget) on these envs


# ---------------------------------------------------------------- train.py hooks
def add_cli(parser):
    """CLI flag; called from train.parse_args."""
    parser.add_argument("--sarsa", type=int, choices=[0, 1], default=0,
                        help="1: Deep SARSA target (on-policy) instead of the DQN max target")


def is_sarsa(cfg):
    """True for a Deep SARSA run (config dict or summary dict)."""
    return bool(cfg.get("sarsa", 0))


def target_q(target_net, next_obs, eps, rng, q_of_actions):
    """Q_target(X', A') with A' ~ eps-greedy w.r.t. the target net at the CURRENT eps.

    Works with the (batch, D, K) output of QNetwork: for the discrete tasks D = 1 and
    A' is a single action; with D > 1 every dimension explores together.
    """
    q_all = target_net(next_obs)                       # (B, D, K)
    B, D, K = q_all.shape
    a_greedy = q_all.argmax(2)                         # (B, D)
    a_rand = torch.from_numpy(rng.integers(K, size=(B, D)))
    explore = torch.from_numpy(rng.random(B) < eps).unsqueeze(1)
    a_next = torch.where(explore, a_rand, a_greedy)
    return q_of_actions(q_all, a_next)


# -------------------------------------------------------------- configs.py hooks
def stage_runs(grid, envs, target_settings, mujoco_lrs=(3e-4, 1e-3), mujoco_seeds=range(5)):
    """The `sarsa` stage; called from configs.stage_runs with its own helpers.
    `envs` (the launcher's default list) is ignored: the stage covers the report's tasks."""
    hard = target_settings(include_soft=False, hard=HARD_C)
    # order = priority for the report: the tasks with a DQN figure first
    runs = grid(["CartPole-v1"], LRS, hard)
    runs += [dict(r, switch_every=NONSTAT_SWITCH) for r in grid(["CartPole-NS"], LRS, hard)]
    runs += grid(["LunarLander-v3"], LRS, hard)
    runs += grid(MUJOCO_ENVS, list(mujoco_lrs), hard, seeds=list(mujoco_seeds))
    runs += grid(["Acrobot-v1", "FrozenLake-v1"], LRS, hard)
    return [dict(r, sarsa=1) for r in runs]


# --------------------------------------------------------------- launch.py hook
def cli_args(run):
    """Extra command-line arguments for a run of the sarsa stage."""
    return ["--sarsa", "1"] if is_sarsa(run) else []


# -------------------------------------------------------------- analyze.py hook
def comparison_table(runs, compare, eps_frac=GRID_EPS_FRAC):
    """DQN (max target) vs Deep SARSA (on-policy target) on the shared cells."""
    base = runs[runs.eps_frac == eps_frac]
    a = (base.algo == "dqn").values
    b = (base.algo == ALGO).values
    return compare(base, a, b, ["env", "lr", "target", "C", "tau"],
                   lambda r: "DQN " + r.tlabel, lambda r: "SARSA " + r.tlabel)


REPORT_TITLE = "Complementary algorithm — DQN vs Deep SARSA (on-policy target)"
CSV_NAME = "h5_sarsa_vs_dqn.csv"

# ------------------------------------------------------------ smoke_test.py hook
SMOKE_CASE = ["--env", "Acrobot-v1", "--target", "hard", "--C", "10", "--sarsa", "1"]
