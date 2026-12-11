"""
PQN -- Parallelised Q-Network (Gallici et al., "Simplifying Deep Temporal Difference Learning",
ICLR 2025), in PyTorch on CPU, following the reference implementation (purejaxql, pqn_gymnax.py):

  * NO target network and NO replay buffer: online Q-learning on a vectorized environment.
  * N parallel environments (num_envs) are stepped together for num_steps steps (a rollout).
  * Q(lambda) targets are computed once per rollout, backwards in time, with the network
    parameters at the start of the update:
        R_t = r_t + gamma * [ lambda * R_{t+1} + (1 - lambda) * max_a Q(s_{t+1}, a) ]
    The chain is cut at episode ends. At a true termination nothing is bootstrapped; at a
    time-limit truncation we bootstrap from max_a Q(final observation) (purejaxql treats
    truncation as termination; bootstrapping is the correct choice for time limits and the
    same convention as our DQN).
  * The rollout (num_envs * num_steps transitions) is used for num_epochs epochs of
    num_minibatches minibatches; loss = 0.5 * MSE; RAdam; gradient-norm clipping.
  * Network normalization is a studied factor: norm="layer" (LayerNorm after each hidden
    layer, as recommended by the paper) or norm="none".

Differences from the reference config (stated in the report): same MLP size as our DQN
(128-128) and the same epsilon schedule (1.0 -> 0.05 over the env's fixed eps_decay_steps), a constant
learning rate (the learning rate is a studied factor), and the same observation/reward handling
as DQN (reward scaling only for HumanoidStandup, see configs.ENVS).

Outputs are identical in format to train.py (episodes.csv, evals.csv, summary.json), so
launch.py and analyze.py treat both algorithms the same way. Run through train.py:
  python train.py --algo pqn --env CartPole-v1 --lr 3e-4 --norm layer --seed 0
"""

import csv
import json
import math
import os
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

import configs
from train import (QNetwork, action_shape, epsilon, evaluate, gravity_at, make_env, q_max,
                   q_of_actions, set_seed, to_env_action)


def compute_lambda_returns(rew, term, done, v_next, gamma, lam):
    """Q(lambda) targets for one rollout. All inputs (T, N) tensors; v_next[t] = max_a Q(s_{t+1})
    where s_{t+1} is the final observation of the episode if it ended at t."""
    T = rew.shape[0]
    G = torch.zeros_like(rew)
    nxt = v_next[T - 1]                         # last step: plain one-step bootstrap
    for t in range(T - 1, -1, -1):
        if t == T - 1:
            boot = v_next[t]
        else:
            mixed = (1.0 - lam) * v_next[t] + lam * nxt
            boot = torch.where(done[t] > 0, v_next[t], mixed)   # chain cut at episode end
        G[t] = rew[t] + gamma * (1.0 - term[t]) * boot
        nxt = G[t]
    return G


def run(cfg, out_root="results", verbose=True):
    torch.set_num_threads(1)
    name = configs.run_name(cfg)
    run_dir = os.path.join(out_root, name)
    os.makedirs(run_dir, exist_ok=True)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    N, TR = cfg["num_envs"], cfg["num_steps"]
    envs = [make_env(cfg) for _ in range(N)]
    eval_env = make_env(cfg)
    nonstat = "gravities" in cfg
    gravity = gravity_at(cfg, 0) if nonstat else None
    if nonstat:
        for e in envs:
            e.unwrapped.gravity = gravity
    obs_dim = envs[0].observation_space.shape[0]
    D, K = action_shape(envs[0])
    discrete = isinstance(envs[0].action_space, gym.spaces.Discrete)
    eval_seeds = [10_000 + 100 * cfg["seed"] + k for k in range(cfg["eval_episodes"])]

    qnet = QNetwork(obs_dim, D, K, cfg["hidden"], norm=cfg["norm"])
    opt = torch.optim.RAdam(qnet.parameters(), lr=cfg["lr"])

    T, gamma, lam = cfg["total_timesteps"], cfg["gamma"], cfg["lam"]
    batch = N * TR
    mb = batch // cfg["num_minibatches"]
    n_updates = math.ceil(T / batch)
    eval_every = cfg["eval_every"]

    obs = np.stack([e.reset(seed=cfg["seed"] * 1000 + i)[0] for i, e in enumerate(envs)]).astype(np.float32)
    ep_ret, ep_len = np.zeros(N), np.zeros(N, np.int64)
    episodes, evals = [], []
    win_loss, win_q, win_qmean = [], 0.0, []
    max_abs_q, first_exceed_step, nan_step = 0.0, None, None
    step, n_grad, next_eval = 0, 0, eval_every
    t0 = time.time()

    B_obs = np.zeros((TR, N, obs_dim), np.float32)
    B_next = np.zeros((TR, N, obs_dim), np.float32)
    B_act = np.zeros((TR, N, D), np.int64)
    B_rew = np.zeros((TR, N), np.float32)
    B_term = np.zeros((TR, N), np.float32)
    B_done = np.zeros((TR, N), np.float32)

    for _ in range(n_updates):
        # ------------------------------------------------------------- rollout
        for t in range(TR):
            if nonstat and gravity_at(cfg, step) != gravity:
                gravity = gravity_at(cfg, step)
                for e in envs:
                    e.unwrapped.gravity = gravity
            eps = epsilon(step, T, cfg["eps_start"], cfg["eps_end"], cfg["eps_frac"])
            with torch.no_grad():
                greedy = qnet(torch.from_numpy(obs)).argmax(2).numpy()      # (N, D)
            explore = rng.random(N) < eps
            act = np.where(explore[:, None], rng.integers(K, size=(N, D)), greedy)
            B_obs[t], B_act[t] = obs, act
            for i, e in enumerate(envs):
                o2, r, term, trunc, _ = e.step(to_env_action(act[i], discrete))
                B_rew[t, i] = r * cfg.get("reward_scale", 1.0)      # training targets only
                B_term[t, i], B_done[t, i] = float(term), float(term or trunc)
                B_next[t, i] = o2                       # final observation if the episode ended
                ep_ret[i] += r
                ep_len[i] += 1
                if term or trunc:
                    episodes.append((step + i + 1, ep_ret[i], int(ep_len[i]), gravity if nonstat else ""))
                    ep_ret[i], ep_len[i] = 0.0, 0
                    o2, _ = e.reset()
                obs[i] = o2
            step += N

            # ---- evaluation at every multiple of eval_every env steps
            if step >= next_eval:
                if nonstat:
                    eval_env.unwrapped.gravity = gravity
                ret, dret, q0 = evaluate(qnet, eval_env, eval_seeds, gamma, cfg.get("reward_scale", 1.0))
                evals.append(dict(
                    step=next_eval, gravity=gravity if nonstat else "", eval_return=ret,
                    mc_disc_return=dret, q_s0=q0, bias=q0 - dret, max_abs_q_window=win_q,
                    max_abs_q_cum=max_abs_q,
                    mean_q_batch=float(np.mean(win_qmean)) if win_qmean else float("nan"),
                    loss=float(np.mean(win_loss)) if win_loss else float("nan"),
                    eps=eps, grad_steps=n_grad, wall=time.time() - t0))
                win_loss, win_q, win_qmean = [], 0.0, []
                next_eval += eval_every
                if verbose:
                    ev = evals[-1]
                    print(f"[{name}] step {ev['step']:>7}  eval {ret:8.1f}  Q(s0) {q0:9.2f}  MC {dret:8.2f}  "
                          f"max|Q| {ev['max_abs_q_window']:9.2f}  eps {eps:.3f}  {ev['wall']:.0f}s", flush=True)

        # ------------------------------------------------------------- Q(lambda) targets
        with torch.no_grad():
            v_next = q_max(qnet(torch.from_numpy(B_next.reshape(-1, obs_dim)))).view(TR, N)
            G = compute_lambda_returns(torch.from_numpy(B_rew), torch.from_numpy(B_term),
                                       torch.from_numpy(B_done), v_next, gamma, lam)

        # ------------------------------------------------------------- epochs x minibatches
        o_all = torch.from_numpy(B_obs.reshape(-1, obs_dim))
        a_all = torch.from_numpy(B_act.reshape(-1, D))
        g_all = G.reshape(-1)
        stop = False
        for _ in range(cfg["num_epochs"]):
            perm = torch.from_numpy(rng.permutation(batch))
            for k in range(cfg["num_minibatches"]):
                idx = perm[k * mb:(k + 1) * mb]
                q_all = qnet(o_all[idx])
                q = q_of_actions(q_all, a_all[idx])
                loss = 0.5 * ((q - g_all[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(qnet.parameters(), cfg["max_grad_norm"])
                opt.step()
                n_grad += 1
                lval, qmax = loss.item(), q_all.detach().abs().max().item()
                if not (math.isfinite(lval) and math.isfinite(qmax)):
                    nan_step, stop = step, True
                    if verbose:
                        print(f"[{name}] NaN/inf at step {nan_step}; stopping.")
                    break
                win_loss.append(lval)
                win_qmean.append(q.detach().mean().item())
                win_q = max(win_q, qmax)
                max_abs_q = max(max_abs_q, qmax)
                if first_exceed_step is None and qmax > cfg["q_bound"]:
                    first_exceed_step = step
            if stop:
                break
        if stop:
            break

    wall = time.time() - t0
    steps_done = nan_step if nan_step is not None else step
    rets = [e[1] for e in episodes]
    n_last = max(1, int(0.1 * len(rets)))
    summary = dict(
        config=cfg, run_name=name, steps_done=steps_done, grad_steps=n_grad, n_episodes=len(rets),
        final_return_train=float(np.mean(rets[-n_last:])) if rets else float("nan"),
        final_return_eval=float(np.mean([e["eval_return"] for e in evals[-3:]])) if evals else float("nan"),
        max_abs_q=max_abs_q, q_exceeded=first_exceed_step is not None,
        first_exceed_step=first_exceed_step, nan=nan_step is not None, nan_step=nan_step,
        wall_seconds=wall, steps_per_second=steps_done / max(wall, 1e-9),
        torch_version=torch.__version__, gym_version=gym.__version__,
    )
    episodes.sort(key=lambda e: e[0])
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
    os.replace(tmp, os.path.join(run_dir, "summary.json"))
    for e in envs:
        e.close()
    eval_env.close()
    return summary
