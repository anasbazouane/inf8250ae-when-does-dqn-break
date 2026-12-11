"""
Single-file DQN / Double DQN for the stability study (CleanRL-style, PyTorch, CPU).

Studied factors (CLI arguments):
  --lr               learning rate (Adam)
  --target hard|soft hard copy every C gradient steps, or Polyak averaging with rate tau
  --C                hard-update period, in GRADIENT steps (C=1 -> target == online net)
  --tau              Polyak rate applied after every gradient step (soft mode)
  --double 0|1       DQN target (max over target net) or Double DQN target
  --sarsa 0|1        Deep SARSA target (extension, see sarsa.py)
  --eps-frac         epsilon decay length as a fraction of the budget (default: the env's fixed
                     eps_decay_steps / budget, so exploration does not depend on the budget)

Everything else is fixed per environment in configs.py.

Outputs (in <out>/<run_name>/):
  episodes.csv   one row per TRAINING episode: step, return, length
  evals.csv      one row per evaluation point: greedy return, Q(s0), MC discounted return,
                 overestimation bias, max |Q| on training batches, loss, ...
  summary.json   config + headline numbers; written LAST (its presence = run complete)

Example:
  python train.py --env CartPole-v1 --lr 1e-3 --target hard --C 100 --seed 0
"""

import argparse
import csv
import json
import math
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import configs
import sarsa


# ----------------------------------------------------------------------------- model
class QNetwork(nn.Module):
    """MLP Q-network. Output shape (batch, D, K): D action dimensions with K levels each.
    Discrete envs: D = 1, K = number of actions (plain DQN). MuJoCo: one head of K levels per
    joint, combined by averaging (decoupled Q-network, Seyde et al. 2023):
        Q(s, a) = mean_d Q_d(s, a_d),   max_a Q(s, a) = mean_d max_k Q_d(s, k).
    `norm="layer"` adds LayerNorm after every hidden Linear layer (used by PQN)."""

    def __init__(self, obs_dim, n_dims, n_bins, hidden, norm="none"):
        super().__init__()
        self.D, self.K = n_dims, n_bins
        layers, d = [], obs_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if norm == "layer":
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            d = h
        layers.append(nn.Linear(d, n_dims * n_bins))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).view(-1, self.D, self.K)


def q_of_actions(q_all, act):
    """Q(s, a) for a batch: q_all (B, D, K), act (B, D) -> (B,)."""
    return q_all.gather(2, act.unsqueeze(2)).squeeze(2).mean(1)


def q_max(q_all):
    """max_a Q(s, a): (B, D, K) -> (B,)."""
    return q_all.max(2).values.mean(1)


# ----------------------------------------------------------------------------- replay
class ReplayBuffer:
    def __init__(self, capacity, obs_dim, rng, n_dims=1):
        self.cap, self.rng, self.i, self.full = capacity, rng, 0, False
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, n_dims), np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.term = np.zeros(capacity, np.float32)  # 1 only for TRUE termination (not truncation)

    def add(self, o, a, r, no, term):
        self.obs[self.i], self.act[self.i], self.rew[self.i] = o, a, r
        self.next_obs[self.i], self.term[self.i] = no, float(term)
        self.i = (self.i + 1) % self.cap
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, n):
        idx = self.rng.integers(0, len(self), size=n)
        t = torch.from_numpy
        return (t(self.obs[idx]), t(self.act[idx]), t(self.rew[idx]),
                t(self.next_obs[idx]), t(self.term[idx]))


# ----------------------------------------------------------------------------- environments
class OneHot(gym.ObservationWrapper):
    """Discrete observation (e.g. FrozenLake's state index) -> one-hot float vector."""

    def __init__(self, env):
        super().__init__(env)
        self.n = env.observation_space.n
        self.observation_space = gym.spaces.Box(0.0, 1.0, (self.n,), np.float32)

    def observation(self, obs):
        v = np.zeros(self.n, np.float32)
        v[int(obs)] = 1.0
        return v


class DiscretizeAction(gym.ActionWrapper):
    """Continuous Box action (MuJoCo) -> one index in {0..K-1} per action dimension, mapped to
    K evenly spaced values between the action bounds (K=3: low, 0, high)."""

    def __init__(self, env, n_bins):
        super().__init__(env)
        lo, hi = env.action_space.low, env.action_space.high
        self.levels = np.linspace(lo, hi, n_bins).T.astype(np.float32)   # (D, K)
        self.action_space = gym.spaces.MultiDiscrete([n_bins] * len(lo))

    def action(self, a):
        return self.levels[np.arange(len(a)), np.asarray(a, dtype=np.int64)]


class NormalizeObs(gym.ObservationWrapper):
    """Fixed affine normalization (MuJoCo): (obs - mean) / std, clipped to [-clip, clip]. The
    statistics are computed ONCE per environment from random-policy steps with a fixed seed
    (obs_stats), so every run, every parallel env and the evaluation env use the same transform."""

    def __init__(self, env, mean, std, clip=10.0):
        super().__init__(env)
        self.mean, self.std, self.clip = mean, std, clip
        self.observation_space = gym.spaces.Box(-clip, clip, env.observation_space.shape, np.float32)

    def observation(self, obs):
        return np.clip((obs - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)


_OBS_STATS = {}


def obs_stats(cfg, n_steps=10_000, min_std=1e-2):
    """Mean / std of observations under a uniform random policy (seed 0), cached per process."""
    key = cfg["env_id"]
    if key not in _OBS_STATS:
        env = gym.make(cfg.get("base_env", cfg["env_id"]), **cfg.get("env_kwargs", {}))
        env.action_space.seed(0)
        obs, _ = env.reset(seed=0)
        O = [obs]
        for _ in range(n_steps):
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            O.append(obs)
            if term or trunc:
                obs, _ = env.reset()
        O = np.asarray(O, np.float64)
        _OBS_STATS[key] = (O.mean(0).astype(np.float32), np.maximum(O.std(0), min_std).astype(np.float32))
        env.close()
    return _OBS_STATS[key]


def action_shape(env):
    """(D, K) for the Q-network: Discrete(n) -> (1, n); MultiDiscrete([K]*D) -> (D, K)."""
    sp = env.action_space
    if isinstance(sp, gym.spaces.Discrete):
        return 1, int(sp.n)
    return len(sp.nvec), int(sp.nvec[0])


def to_env_action(a_idx, discrete):
    """Network action indices (D,) -> what env.step expects."""
    return int(a_idx[0]) if discrete else a_idx


def make_env(cfg):
    """Build an environment from configs.ENVS:
    - `base_env` lets a study environment reuse a Gymnasium id (CartPole-NS -> CartPole-v1),
    - `env_kwargs` are passed to gym.make (FrozenLake map / slipperiness),
    - discrete observations are one-hot encoded."""
    env = gym.make(cfg.get("base_env", cfg["env_id"]), **cfg.get("env_kwargs", {}))
    if isinstance(env.observation_space, gym.spaces.Discrete):
        env = OneHot(env)
    if cfg.get("obs_norm", False):                      # MuJoCo: fixed observation normalization
        env = NormalizeObs(env, *obs_stats(cfg))
    if isinstance(env.action_space, gym.spaces.Box):   # MuJoCo: discretize each joint
        env = DiscretizeAction(env, cfg.get("n_bins", 3))
    return env


def gravity_at(cfg, step):
    """Non-stationary CartPole: gravity cycles through cfg['gravities'] every switch_every steps."""
    g = cfg["gravities"]
    return g[(step // cfg["switch_every"]) % len(g)]


# ----------------------------------------------------------------------------- helpers
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epsilon(step, total, eps_start, eps_end, eps_frac):
    decay_steps = max(1, int(eps_frac * total))
    return eps_end + (eps_start - eps_end) * max(0.0, 1.0 - step / decay_steps)


@torch.no_grad()
def greedy_indices(qnet, obs):
    """Greedy action indices, one per action dimension: (D,) int array."""
    return qnet(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].argmax(1).numpy()


def greedy_action(qnet, obs, discrete=True):
    return to_env_action(greedy_indices(qnet, obs), discrete)


@torch.no_grad()
def evaluate(qnet, env, seeds, gamma, reward_scale=1.0):
    """Greedy (eps=0) evaluation. Returns undiscounted return, discounted MC return from s0,
    and the predicted max_a Q(s0, a) -- their difference is the overestimation bias.
    Q is divided by reward_scale so that Q(s0) and the MC return are in the same (raw) units."""
    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    rets, disc_rets, q0s = [], [], []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        q0s.append(float(q_max(qnet(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))).item()) / reward_scale)
        done, G, Gd, disc = False, 0.0, 0.0, 1.0
        while not done:
            obs, r, term, trunc, _ = env.step(greedy_action(qnet, obs, discrete))
            G += r
            Gd += disc * r
            disc *= gamma
            done = term or trunc
        rets.append(G)
        disc_rets.append(Gd)
    return float(np.mean(rets)), float(np.mean(disc_rets)), float(np.mean(q0s))


def build_config(args):
    """Merge CLI factors with the fixed per-environment hyperparameters from configs.py."""
    cfg = dict(configs.COMMON)
    cfg.update(configs.ENVS[args.env_id])
    cfg.update(env_id=args.env_id, lr=args.lr, target=args.target, C=args.C, tau=args.tau,
               double=args.double, sarsa=args.sarsa, seed=args.seed, algo=args.algo)
    if args.algo == "pqn":
        cfg.update(configs.PQN)                 # PQN's own fixed settings
        cfg.update(norm=args.norm, target="none", C=0, tau=0.0, double=0)
    if args.total_timesteps is not None:
        cfg["total_timesteps"] = args.total_timesteps
    # exploration: a fixed number of env steps (configs.ENVS[env]["eps_decay_steps"]) unless
    # --eps-frac is given explicitly (the launcher always passes the value computed in configs.py)
    cfg["eps_frac"] = (args.eps_frac if args.eps_frac is not None
                       else configs.eps_frac_for(args.env_id, cfg["total_timesteps"]))
    if args.eps_end is not None:
        cfg["eps_end"] = args.eps_end
    if args.switch_every is not None:
        cfg["switch_every"] = args.switch_every
    if cfg["target"] == "hard":
        cfg["tau"] = 1.0
    elif cfg["target"] == "soft":
        cfg["C"] = 1
    cfg["q_bound"] = configs.q_bound(args.env_id, cfg["gamma"])
    cfg["hidden"] = list(cfg["hidden"])
    return cfg


# ----------------------------------------------------------------------------- main loop
def run(cfg, out_root="results", verbose=True):
    torch.set_num_threads(1)  # important: we run many processes in parallel
    run_dir = os.path.join(out_root, configs.run_name(cfg))
    os.makedirs(run_dir, exist_ok=True)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    env = make_env(cfg)
    eval_env = make_env(cfg)
    nonstat = "gravities" in cfg
    gravity = gravity_at(cfg, 0) if nonstat else None
    if nonstat:
        env.unwrapped.gravity = gravity
    obs_dim = env.observation_space.shape[0]
    D, K = action_shape(env)
    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    eval_seeds = [10_000 + 100 * cfg["seed"] + k for k in range(cfg["eval_episodes"])]

    qnet = QNetwork(obs_dim, D, K, cfg["hidden"])
    target = QNetwork(obs_dim, D, K, cfg["hidden"])
    target.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=cfg["lr"])
    buf = ReplayBuffer(cfg["buffer_size"], obs_dim, rng, D)

    T, gamma = cfg["total_timesteps"], cfg["gamma"]
    eval_interval = cfg["eval_every"]
    episodes, evals = [], []
    ep_ret, ep_len, n_grad = 0.0, 0, 0
    win_loss, win_q, win_qmean = [], 0.0, []   # stats since last evaluation
    max_abs_q, first_exceed_step, nan_step = 0.0, None, None
    t0 = time.time()

    obs, _ = env.reset(seed=cfg["seed"])
    for step in range(T):
        # ---- non-stationarity: switch gravity (immediately, even mid-episode)
        if nonstat and gravity_at(cfg, step) != gravity:
            gravity = gravity_at(cfg, step)
            env.unwrapped.gravity = gravity

        # ---- act (eps-greedy, own RNG for reproducibility)
        eps = epsilon(step, T, cfg["eps_start"], cfg["eps_end"], cfg["eps_frac"])
        if rng.random() < eps:   # (discrete: same RNG calls as before -> identical runs)
            a = np.array([rng.integers(K)]) if discrete else rng.integers(K, size=D)
        else:
            a = greedy_indices(qnet, obs)
        next_obs, r, term, trunc, _ = env.step(to_env_action(a, discrete))
        buf.add(obs, a, r * cfg.get("reward_scale", 1.0), next_obs, term)   # bootstrap through truncation
        ep_ret += r
        ep_len += 1
        if term or trunc:
            episodes.append((step + 1, ep_ret, ep_len, gravity if nonstat else ""))
            ep_ret, ep_len = 0.0, 0
            obs, _ = env.reset()
        else:
            obs = next_obs

        # ---- learn
        if step >= cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            o, act, rew, no, tm = buf.sample(cfg["batch_size"])
            q_all = qnet(o)
            q = q_of_actions(q_all, act)
            with torch.no_grad():
                if sarsa.is_sarsa(cfg):
                    q_next = sarsa.target_q(target, no, eps, rng, q_of_actions)   # extension
                elif cfg["double"]:
                    a_star = qnet(no).argmax(2)                         # select with online net
                    q_next = q_of_actions(target(no), a_star)           # evaluate with target net
                else:
                    q_next = q_max(target(no))
                y = rew + gamma * (1.0 - tm) * q_next
            loss = F.smooth_l1_loss(q, y)   # Huber loss, as in Mnih et al. (2015)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(qnet.parameters(), cfg["max_grad_norm"])
            opt.step()
            n_grad += 1

            lval, qmax = loss.item(), q_all.detach().abs().max().item()
            if not (math.isfinite(lval) and math.isfinite(qmax)):
                nan_step = step + 1
                if verbose:
                    print(f"[{configs.run_name(cfg)}] NaN/inf at step {nan_step}; stopping.")
                break
            win_loss.append(lval)
            win_qmean.append(q.detach().mean().item())
            win_q = max(win_q, qmax)
            max_abs_q = max(max_abs_q, qmax)
            if first_exceed_step is None and qmax > cfg["q_bound"]:
                first_exceed_step = step + 1

            # ---- target update
            if cfg["target"] == "hard":
                if n_grad % cfg["C"] == 0:
                    target.load_state_dict(qnet.state_dict())
            else:
                with torch.no_grad():
                    for p_t, p in zip(target.parameters(), qnet.parameters()):
                        p_t.mul_(1.0 - cfg["tau"]).add_(p, alpha=cfg["tau"])

        # ---- evaluate
        if (step + 1) % eval_interval == 0:
            if nonstat:   # evaluate under the dynamics the agent is currently facing
                eval_env.unwrapped.gravity = gravity
            ret, dret, q0 = evaluate(qnet, eval_env, eval_seeds, gamma, cfg.get("reward_scale", 1.0))
            evals.append(dict(
                step=step + 1, gravity=gravity if nonstat else "", eval_return=ret, mc_disc_return=dret, q_s0=q0, bias=q0 - dret,
                max_abs_q_window=win_q, max_abs_q_cum=max_abs_q,
                mean_q_batch=float(np.mean(win_qmean)) if win_qmean else float("nan"),
                loss=float(np.mean(win_loss)) if win_loss else float("nan"),
                eps=eps, grad_steps=n_grad, wall=time.time() - t0))
            win_loss, win_q, win_qmean = [], 0.0, []
            if verbose:
                e = evals[-1]
                print(f"[{configs.run_name(cfg)}] step {e['step']:>7}  eval {ret:8.1f}  "
                      f"Q(s0) {q0:9.2f}  MC {dret:8.2f}  max|Q| {e['max_abs_q_window']:9.2f}  "
                      f"eps {eps:.3f}  {e['wall']:.0f}s", flush=True)

    wall = time.time() - t0
    steps_done = nan_step if nan_step is not None else T

    # ---- headline numbers (the analysis script recomputes everything from the CSVs)
    rets = [e[1] for e in episodes]
    n_last = max(1, int(0.1 * len(rets)))
    summary = dict(
        config=cfg, run_name=configs.run_name(cfg),
        steps_done=steps_done, grad_steps=n_grad, n_episodes=len(rets),
        final_return_train=float(np.mean(rets[-n_last:])) if rets else float("nan"),
        final_return_eval=float(np.mean([e["eval_return"] for e in evals[-3:]])) if evals else float("nan"),
        max_abs_q=max_abs_q, q_exceeded=first_exceed_step is not None,
        first_exceed_step=first_exceed_step, nan=nan_step is not None, nan_step=nan_step,
        wall_seconds=wall, steps_per_second=steps_done / max(wall, 1e-9),
        torch_version=torch.__version__, gym_version=gym.__version__,
    )

    with open(os.path.join(run_dir, "episodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "return", "length", "gravity"])
        w.writerows(episodes)
    if evals:
        with open(os.path.join(run_dir, "evals.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(evals[0].keys()))
            w.writeheader()
            w.writerows(evals)
    tmp = os.path.join(run_dir, "summary.json.tmp")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, os.path.join(run_dir, "summary.json"))  # atomic: marks the run as complete
    env.close()
    eval_env.close()
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["dqn", "pqn"], default="dqn",
                   help="dqn (DQN / Double DQN, see --double) or pqn (Parallelised Q-Network)")
    p.add_argument("--norm", choices=["layer", "none"], default="layer", help="PQN only: LayerNorm or none")
    p.add_argument("--env", dest="env_id", default="CartPole-v1", choices=list(configs.ENVS))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--target", choices=["hard", "soft", "none"], default="hard", help="none: PQN (no target network)")
    p.add_argument("--C", type=int, default=100, help="hard update period (gradient steps)")
    p.add_argument("--tau", type=float, default=0.01, help="Polyak rate (soft mode)")
    p.add_argument("--double", type=int, choices=[0, 1], default=0)
    sarsa.add_cli(p)
    p.add_argument("--eps-frac", type=float, default=None)
    p.add_argument("--eps-end", type=float, default=None)
    p.add_argument("--total-timesteps", type=int, default=None,
                   help="override the env budget (1M baseline stage, smoke tests)")
    p.add_argument("--switch-every", type=int, default=None,
                   help="CartPole-NS only: env steps between gravity switches")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.algo == "pqn":
        from pqn import run as run_pqn
        s = run_pqn(build_config(a), out_root=a.out, verbose=not a.quiet)
    else:
        s = run(build_config(a), out_root=a.out, verbose=not a.quiet)
    print(json.dumps({k: s[k] for k in ["run_name", "final_return_train", "final_return_eval",
                                        "max_abs_q", "q_exceeded", "nan", "wall_seconds",
                                        "steps_per_second"]}, indent=2))
