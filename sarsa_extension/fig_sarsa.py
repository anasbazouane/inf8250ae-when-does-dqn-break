"""Figure: growth of max|Q| for DQN and Deep SARSA at C = 10, CartPole and HumanoidStandup."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_sarsa import load, env_key, OUT   # also puts the shared code on the path
import configs

runs, curves = load()
panels = [("CartPole-v1", [3e-4, 3e-3]), ("HumanoidStandup-v5", [3e-4, 1e-3])]
COL = {0: "#1f77b4", 1: "#d62728"}
fig, axs = plt.subplots(1, 2, figsize=(8.2, 2.45))
for ax, (env, lrs) in zip(axs, panels):
    T = int(runs[runs.env == env].budget.iloc[0])
    for i, lr in enumerate(lrs):
        for algo, ls in (("dqn", "-"), ("sarsa", "--")):
            evs = [ev for (e, a, l, C, s), ev in curves.items() if e == env and a == algo and l == lr and C == 10]
            grid = np.arange(5000, T + 1, 5000)
            M = np.array([np.interp(grid, ev["step"], ev["max_abs_q_window"].clip(lower=1e-3)) for ev in evs])
            med = np.median(M, 0)
            ax.plot(grid, med, ls, color=COL[i], lw=1.8)
    ax.axhline(configs.q_bound(env_key(env)), color="0.4", lw=0.8, ls=":")
    if env.startswith("CartPole"):
        ax.text(T * 0.99, configs.q_bound(env_key(env)) * 1.5, "divergence bound", ha="right", va="bottom", fontsize=7, color="0.3")
    else:
        ax.text(T * 0.55, configs.q_bound(env_key(env)) / 1.9, "divergence bound", ha="left", va="top", fontsize=7, color="0.3")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))
    ax.set_yscale("log"); ax.set_xlabel("environment steps")
    ax.set_title(f"{env}, $C=10$, $\\alpha={lrs[0]:g}$ (blue) and ${lrs[1]:g}$ (red)", fontsize=8.5)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlim(0, T)
axs[0].set_ylabel(r"median $\max|Q|$ on training batches")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color="0.2", ls="-", lw=1.8, label="DQN"),
           Line2D([], [], color="0.2", ls="--", lw=1.8, label="Deep SARSA"),
           Line2D([], [], color=COL[0], lw=3, label="smaller $\\alpha$"),
           Line2D([], [], color=COL[1], lw=3, label="larger $\\alpha$")]
fig.legend(handles=handles, ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.04, 1, 1))
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "figures", f"fig_sarsa_maxq.{ext}"), dpi=160, bbox_inches="tight")
print("ok")
