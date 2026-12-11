"""
Central configuration for the DQN stability study.

Everything that is FIXED across runs lives here (per environment), together with
the experiment grids (stages) and the pre-registered divergence criterion.

Rule of the study: once the pilot is done, FREEZE this file (commit it, note the
date in FROZEN_ON) and never change it while the main experiments are running.
"""

from itertools import product

import sarsa

FROZEN_ON = "2026-11-26"  # date the pilot decisions were frozen (update once after the pilot)

# --------------------------------------------------------------------------------------
# Fixed hyperparameters (NOT studied). Values chosen from the pilot (see PILOT_NOTES.md).
# --------------------------------------------------------------------------------------
COMMON = dict(
    gamma=0.99,
    batch_size=128,
    buffer_size=50_000,
    hidden=(128, 128),        # two-hidden-layer MLP, ReLU
    train_freq=4,             # one gradient step every 4 environment steps
    eps_start=1.0,
    eps_end=0.05,             # fixed for the main grid
    # epsilon decays linearly from eps_start to eps_end over a FIXED NUMBER OF ENVIRONMENT STEPS
    # per environment (ENVS[env]["eps_decay_steps"]), independent of the run's budget: changing
    # total_timesteps (or the 1M baseline) does not stretch or shrink exploration. The run's
    # eps_frac (in its folder name) is derived: eps_frac = eps_decay_steps / total_timesteps.
    eval_episodes=5,          # greedy (eps=0) evaluation episodes at each evaluation point
    eval_every=5_000,         # env steps between evaluation points (TA feedback; was 20 points/run)
    max_grad_norm=10.0,       # gradient clipping (same for all runs)
)

ENVS = {
    "CartPole-v1": dict(
        total_timesteps=150_000,  # pilot: 100k was too short for alpha=3e-4 to converge
        eps_decay_steps=15_000,
        learning_starts=1_000,
        r_max=1.0,            # max |reward| per step -> |Q| <= r_max / (1 - gamma) = 100
        random_return=22.0,   # approx. return of a uniform random policy
        solved_return=500.0,  # max achievable return (truncation at 500)
    ),
    "Acrobot-v1": dict(
        total_timesteps=100_000,
        eps_decay_steps=10_000,
        learning_starts=1_000,
        r_max=1.0,            # rewards are -1 per step -> |Q| <= 100
        random_return=-500.0,
        solved_return=-80.0,  # good policies reach about -80 / -70
    ),
    # Non-stationary: CartPole whose gravity cycles through `gravities` every `switch_every`
    # environment steps. The agent does not observe gravity.
    "CartPole-NS": dict(
        base_env="CartPole-v1",
        gravities=[9.8, 15.0],
        switch_every=25_000,      # default; the 'nonstat' stage varies it (SWITCH_EVERY)
        total_timesteps=150_000,
        eps_decay_steps=15_000,
        learning_starts=1_000,
        r_max=1.0,
        random_return=22.0,
        solved_return=500.0,
    ),
    # Sparse reward: +1 only when reaching the goal, 0 otherwise. One-hot observations.
    "FrozenLake-v1": dict(
        env_kwargs=dict(map_name="4x4", is_slippery=True),
        total_timesteps=100_000,
        eps_decay_steps=10_000,
        learning_starts=1_000,
        r_max=1.0,
        random_return=0.015,      # uniform random policy, 4x4 slippery
        solved_return=0.74,       # approx. optimal success rate on 4x4 slippery
        eval_episodes=50,         # returns are 0/1: 5 episodes would be far too noisy
    ),
    "LunarLander-v3": dict(
        total_timesteps=300_000,
        eps_decay_steps=30_000,
        learning_starts=5_000,
        r_max=100.0,          # crash/land bonus is +-100; shaping is smaller
        random_return=-180.0,
        solved_return=200.0,  # official "solved" threshold
    ),
    # ---- MuJoCo (continuous control, TA feedback Dec 9). Each joint's action is discretized into
    # n_bins evenly spaced levels and the Q-network has one head per joint (decoupled Q).
    # obs_norm: fixed observation normalization (random-policy statistics, seed 0, clip +-10).
    # reward_scale: multiplies rewards in the TRAINING targets only (returns, bias and plots stay
    # in raw units); used for HumanoidStandup whose rewards are ~25-470 per step.
    # random_return = uniform random policy over those levels (measured); solved_return = a
    # reference level for normalization only.
    "InvertedPendulum-v5": dict(
        total_timesteps=100_000, learning_starts=1_000, n_bins=5, eps_decay_steps=10_000, obs_norm=True,
        r_max=1.0, random_return=2.4, solved_return=1000.0,
        eval_every=10_000,
    ),
    "HalfCheetah-v5": dict(
        total_timesteps=300_000, learning_starts=5_000, n_bins=3, eps_decay_steps=30_000, obs_norm=True,
        r_max=10.0, random_return=-370.0, solved_return=4800.0,
        eval_every=10_000,
    ),
    "HumanoidStandup-v5": dict(
        total_timesteps=300_000, learning_starts=5_000, n_bins=3, eps_decay_steps=30_000, obs_norm=True,
        reward_scale=0.01,
        r_max=470.0,              # standing: torso height / timestep ~ 1.4 / 0.003 random_return=36900.0, solved_return=100_000.0,
        eval_every=10_000,
    ),
}

# --------------------------------------------------------------------------------------
# Pre-registered divergence criterion (decided after the pilot, BEFORE the main runs)
# --------------------------------------------------------------------------------------
DIVERGENCE = dict(
    # (a) Q-value explosion: max |Q| on a training batch exceeds q_factor * r_max / (1 - gamma),
    #     or any NaN / inf appears in the loss or Q-values.
    q_factor=10.0,
    # (b) Return collapse: the run reached a normalized eval score >= collapse_min_peak at some
    #     point, but its final normalized eval score is < collapse_frac * peak.
    #     normalized score = (R - random_return) / (solved_return - random_return)
    collapse_min_peak=0.5,
    collapse_frac=0.5,
    # final eval score = mean of the evaluation points in the last `final_window` fraction of the
    # budget (0.15 -> last 22.5k steps of CartPole). With the original 20 evaluation points this
    # is exactly the last 3 points, so the criterion is unchanged for runs made before Dec 8.
    final_window=0.15,
    # In the non-stationary env a return drop right after a gravity switch is the effect under
    # study, not instability: there only (a) Q explosion counts as divergence.
    # (Collapse is still reported separately as collapse_rate.)
    no_collapse_envs=["CartPole-NS"],
)


# PQN fixed settings (reference: purejaxql pqn_cartpole config), see pqn.py for the deviations.
PQN = dict(
    num_envs=32,           # parallel environments
    num_steps=64,          # steps per environment per rollout -> 2048 transitions per update
    num_epochs=4,          # passes over each rollout
    num_minibatches=16,    # -> minibatches of 128, 64 gradient steps per update
    lam=0.95,              # lambda of the Q(lambda) targets
)
PQN_NORMS = ["layer", "none"]      # studied factor for PQN: LayerNorm on / off


def q_bound(env_id, gamma=COMMON["gamma"]):
    """Absolute Q-value bound used by the divergence criterion (a), in the units the network
    learns (i.e. after reward_scale)."""
    e = ENVS[env_id]
    return DIVERGENCE["q_factor"] * e["r_max"] * e.get("reward_scale", 1.0) / (1.0 - gamma)


# --------------------------------------------------------------------------------------
# Factors under study
# --------------------------------------------------------------------------------------
LRS = [1e-4, 3e-4, 1e-3, 3e-3]
HARD_C = [1, 10, 100, 1000]       # target update period, in GRADIENT steps (C=1: no target net)
SOFT_TAU = [0.1, 0.01, 0.001]     # Polyak rate per gradient step; effective lag ~ 1/tau
EPS_MULTS = [1, 2, 3, 5]          # exploration stage: decay over 1x, 2x, 3x, 5x eps_decay_steps


def eps_frac_for(env_id, total_timesteps=None, mult=1):
    """eps_frac of a run = (mult * eps_decay_steps) / budget, so exploration lasts the same number
    of environment steps whatever the budget. Grid runs: 0.1, as before (names unchanged)."""
    T = total_timesteps or ENVS[env_id]["total_timesteps"]
    return round(mult * ENVS[env_id]["eps_decay_steps"] / T, 6)
SWITCH_EVERY = [10_000, 25_000]   # CartPole-NS switching frequencies (env steps)
REDUCED_LRS = [1e-4, 3e-4, 1e-3, 3e-3]  # additional environments (1e-4 added after TA feedback)

# Long-run baseline (TA feedback): one configuration per environment trained for 1M steps.
# epsilon decays over the SAME number of steps as in the grid, so the first 150k/300k steps of a
# baseline run are identical to the corresponding grid run (same seed): it is a pure extension.
BASELINE = dict(total_timesteps=1_000_000, lr=3e-4, target="hard", C=100, tau=1.0, double=0)
BASELINE_ENVS = [("CartPole-v1", None), ("CartPole-NS", 10_000), ("CartPole-NS", 25_000),
                 ("FrozenLake-v1", None), ("LunarLander-v3", None)]

# Hard/soft pairs with comparable effective target lag (used for H3)
MATCHED_LAG = [(10, 0.1), (100, 0.01), (1000, 0.001)]

EVAL_SEEDS = list(range(10))      # main experiments
MUJOCO_ENVS = ["InvertedPendulum-v5", "HalfCheetah-v5", "HumanoidStandup-v5"]
MUJOCO_LRS = [3e-4, 1e-3]         # reduced grid (compute): two learning rates
MUJOCO_C = [10, 100, 1000]        # DQN target periods on MuJoCo
MUJOCO_SEEDS = list(range(5))     # 5 seeds on MuJoCo (compute); raise to 10 if time allows
PILOT_SEEDS = [100, 101, 102]     # pilot only -- never reused for evaluation


def target_settings(include_hard=True, include_soft=True, hard=HARD_C, soft=SOFT_TAU):
    out = []
    if include_hard:
        out += [dict(target="hard", C=c, tau=1.0) for c in hard]
    if include_soft:
        out += [dict(target="soft", C=1, tau=t) for t in soft]
    return out


def _grid(envs, lrs, targets, doubles=(0,), eps_mults=(1,), seeds=EVAL_SEEDS):
    runs = []
    for env, lr, tgt, dbl, m, s in product(envs, lrs, targets, doubles, eps_mults, seeds):
        runs.append(dict(env_id=env, lr=lr, double=dbl, eps_frac=eps_frac_for(env, mult=m), seed=s, **tgt))
    return runs


# --------------------------------------------------------------------------------------
# Stages, in PRIORITY order. Run them top to bottom; cut from the bottom if out of time.
# --------------------------------------------------------------------------------------
def stage_runs(stage):
    small = ["CartPole-v1", "Acrobot-v1"]
    if stage == "pilot":
        # Small grid to check learning, timing, and calibrate the divergence criterion.
        return _grid(small, [3e-4, 3e-3],
                     [dict(target="hard", C=1, tau=1.0), dict(target="hard", C=100, tau=1.0),
                      dict(target="soft", C=1, tau=0.01)],
                     seeds=PILOT_SEEDS)
    if stage == "pilot_lunar":
        return _grid(["LunarLander-v3"], [3e-4], [dict(target="hard", C=100, tau=1.0)], seeds=[100])
    if stage == "pilot2":
        # Confirms the 150k CartPole budget at the slowest learning rate (pilot seeds only).
        return _grid(["CartPole-v1"], [1e-4, 3e-4], [dict(target="hard", C=100, tau=1.0)], seeds=PILOT_SEEDS)
    if stage == "hard":       # H1, H2 -- main result
        return _grid(small, LRS, target_settings(include_soft=False))
    if stage == "soft":       # H3
        return _grid(small, LRS, target_settings(include_hard=False))
    if stage == "double":     # H4: Double DQN on the fragile corner (+ one stable column as control)
        return _grid(small, [1e-3, 3e-3], target_settings(include_soft=False), doubles=(1,))
    if stage == "nonstat":    # non-stationary: CartPole with switching gravity
        runs = []
        for sw in SWITCH_EVERY:
            runs += [dict(r, switch_every=sw) for r in
                     _grid(["CartPole-NS"], REDUCED_LRS, target_settings(include_soft=False, hard=[10, 100, 1000]))]
        return runs
    if stage == "sparse":     # sparse reward: FrozenLake; exploration matters here, so 2 eps schedules
        return _grid(["FrozenLake-v1"], REDUCED_LRS, target_settings(include_soft=False, hard=[10, 100, 1000]),
                     eps_mults=(1, 3))
    if stage == "lunar":      # dense reward: reduced grid on LunarLander
        return _grid(["LunarLander-v3"], REDUCED_LRS,
                     target_settings(include_soft=False, hard=[10, 100, 1000]))
    if stage == "baseline":   # 1M-step long-run baseline, 10 seeds per environment
        runs = []
        for env, sw in BASELINE_ENVS:
            T = BASELINE["total_timesteps"]
            ef = eps_frac_for(env, T)    # same absolute decay (in env steps) as the grid
            for s in EVAL_SEEDS:
                r = dict(BASELINE, env_id=env, eps_frac=ef, seed=s)
                if sw is not None:
                    r["switch_every"] = sw
                runs.append(r)
        return runs
    if stage == sarsa.ALGO:   # complementary algorithm, defined in sarsa.py
        return sarsa.stage_runs(_grid, small, target_settings, MUJOCO_LRS, MUJOCO_SEEDS)
    if stage == "pqn":        # PQN on every environment already studied with DQN (same budgets)
        runs = []
        envs = [("CartPole-v1", None), ("CartPole-NS", 10_000), ("CartPole-NS", 25_000),
                ("FrozenLake-v1", None), ("LunarLander-v3", None)]
        for env, sw in envs:
            for lr, norm, s in product(LRS, PQN_NORMS, EVAL_SEEDS):
                r = dict(env_id=env, algo="pqn", norm=norm, lr=lr, target="none", C=0, tau=0.0,
                         double=0, eps_frac=eps_frac_for(env), seed=s)
                if sw is not None:
                    r["switch_every"] = sw
                runs.append(r)
        return runs
    if stage == "mujoco_ddqn":  # Double DQN on MuJoCo: same reduced grid as mujoco_dqn (H4 on MuJoCo)
        runs = []
        for env in MUJOCO_ENVS:
            for lr, s in product(MUJOCO_LRS, MUJOCO_SEEDS):
                base = dict(env_id=env, lr=lr, eps_frac=eps_frac_for(env), seed=s, double=1, algo="dqn")
                runs += [dict(base, **t) for t in target_settings(include_soft=False, hard=MUJOCO_C)]
        return runs
    if stage in ("mujoco_dqn", "mujoco_pqn"):   # MuJoCo, reduced grid, MUJOCO_SEEDS seeds
        runs = []
        for env in MUJOCO_ENVS:
            for lr, s in product(MUJOCO_LRS, MUJOCO_SEEDS):
                base = dict(env_id=env, lr=lr, eps_frac=eps_frac_for(env), seed=s, double=0)
                if stage == "mujoco_dqn":
                    runs += [dict(base, algo="dqn", **t) for t in
                             target_settings(include_soft=False, hard=MUJOCO_C)]
                else:
                    runs += [dict(base, algo="pqn", norm=n, target="none", C=0, tau=0.0) for n in PQN_NORMS]
        return runs
    if stage == "explore":
        # Fill in after the 'hard' stage: pick 2-3 configurations that FAILED to learn
        # (not diverged, just low return). Placeholders below.
        selected = [
            dict(env_id="Acrobot-v1", lr=1e-4, target="hard", C=1000, tau=1.0),
            dict(env_id="CartPole-v1", lr=1e-4, target="hard", C=1000, tau=1.0),
        ]
        runs = []
        for cfg in selected:
            for m in EPS_MULTS[1:]:   # 1x is already in the main grid
                for s in EVAL_SEEDS:
                    runs.append(dict(cfg, double=0, eps_frac=eps_frac_for(cfg["env_id"], mult=m), seed=s))
        return runs
    raise ValueError(f"unknown stage {stage!r}")


STAGES = ["pilot", "pilot_lunar", "pilot2", "hard", "soft", "double", "lunar", "nonstat", "sparse", "baseline",
          "explore", "pqn", "mujoco_dqn", "mujoco_pqn", "mujoco_ddqn", "sarsa"]


def run_name(cfg):
    """Deterministic, human-readable run identifier (also the output folder)."""
    if cfg.get("algo", "dqn") == "pqn":
        algo, tgt = "pqn", ("LN" if cfg.get("norm", "layer") == "layer" else "noNorm")
    else:
        algo = sarsa.ALGO if sarsa.is_sarsa(cfg) else ("ddqn" if cfg.get("double", 0) else "dqn")
        tgt = f"hardC{cfg['C']}" if cfg["target"] == "hard" else f"softT{cfg['tau']:g}"
    env = cfg["env_id"]
    if "gravities" in ENVS[env]:   # the switching frequency is part of the environment's identity
        env += f"_sw{cfg.get('switch_every', ENVS[env]['switch_every'])}"
    T = cfg.get("total_timesteps", ENVS[cfg["env_id"]]["total_timesteps"])
    budget = "" if T == ENVS[cfg["env_id"]]["total_timesteps"] else f"_T{T}"   # e.g. 1M baseline
    return f"{env}/{algo}_lr{cfg['lr']:g}_{tgt}_eps{cfg['eps_frac']:g}{budget}/seed{cfg['seed']}"