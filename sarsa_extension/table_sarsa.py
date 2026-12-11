"""LaTeX table from analysis/h5_sarsa_vs_dqn.csv (booktabs)."""
import os
import pandas as pd, numpy as np
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis")
t = pd.read_csv(os.path.join(OUT, "h5_sarsa_vs_dqn.csv"))
order = ["CartPole-v1", "CartPole-NS_sw10000", "LunarLander-v3", "HumanoidStandup-v5", "Acrobot-v1", "FrozenLake-v1"]
name = {"CartPole-v1": "CartPole", "CartPole-NS_sw10000": "CartPole-NS", "LunarLander-v3": "LunarLander",
        "HumanoidStandup-v5": "HumanoidStandup", "Acrobot-v1": "Acrobot", "FrozenLake-v1": "FrozenLake"}
def ret(env, m, lo, hi):
    if env == "FrozenLake-v1": return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"
    if env == "HumanoidStandup-v5": return f"{m/1000:.0f}k [{lo/1000:.0f}k, {hi/1000:.0f}k]"
    return f"{m:.0f} [{lo:.0f}, {hi:.0f}]"
def step(x): return "--" if not np.isfinite(x) else f"{x/1000:.1f}k"
def lr(v): return {3e-4: r"$3\cdot10^{-4}$", 3e-3: r"$3\cdot10^{-3}$", 1e-3: r"$10^{-3}$"}[v]
rows = []
for env in order:
    g = t[t.env == env].sort_values(["lr", "C"])
    first = True
    for _, r in g.iterrows():
        rs, rd = ret(env, r.ret_sarsa, r.ret_sarsa_lo, r.ret_sarsa_hi), ret(env, r.ret_dqn, r.ret_dqn_lo, r.ret_dqn_hi)
        if r.significant: rs = r"\textbf{" + rs + "}" if r["ret_diff(sarsa-dqn)"] > 0 else rs
        if r.significant and r["ret_diff(sarsa-dqn)"] < 0: rd = r"\textbf{" + rd + "}"
        rows.append(f"{name[env] if first else ''} & {lr(r.lr)} & {int(r.C)} & {rd} & {rs} & "
                    f"{r.div_dqn:.0%} & {r.div_sarsa:.0%} & {step(r.first_exceed_dqn)} & {step(r.first_exceed_sarsa)} \\\\".replace("%", r"\%"))
        first = False
    rows.append(r"\midrule" if env != order[-1] else "")
body = "\n".join(rows)
tex = r"""\begin{tabular}{llr ll rr rr}
\toprule
 & & & \multicolumn{2}{c}{Final eval return [95\,\% CI]} & \multicolumn{2}{c}{Divergence} & \multicolumn{2}{c}{Step of explosion} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Task & $\alpha$ & $C$ & DQN & Deep SARSA & DQN & SARSA & DQN & SARSA \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
"""
open(os.path.join(OUT, "tab_sarsa_vs_dqn.tex"), "w", encoding="utf8").write(tex)
print(tex)
