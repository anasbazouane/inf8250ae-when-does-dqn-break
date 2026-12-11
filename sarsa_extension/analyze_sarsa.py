"""Deep SARSA vs DQN: same cells (env, lr, C), same budgets, same metrics as analyze.py.

Run from the repository root: python sarsa_extension/analyze_sarsa.py [results_dir]
Reads results/<env>/{dqn,sarsa}_lr{lr}_hardC{C}_eps0.1/seed*/ and writes, next to this script,
  analysis/h5_sarsa_vs_dqn.csv      one row per cell: n, final eval return (mean, 95% bootstrap CI),
                                    divergence rate, median first step above the bound, median max|Q|
  analysis/figures/fig_sarsa_*.pdf  curves

Metric definitions follow analyze.py: divergence = max|Q| above q_factor * r_max / (1 - gamma) at any
training batch, or NaN; final eval return = mean of the greedy evaluation points in the last 15% of
the budget; bias = Q(s0) - Monte Carlo return at the same points.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)            # the shared code (configs.py, sarsa.py) lives one level up
sys.path.insert(0, ROOT)
import configs, sarsa

N_BOOT = 10_000
RNG = np.random.default_rng(0)
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
OUT = os.path.join(HERE, "analysis")

def boot_ci(x, n=N_BOOT, alpha=0.05):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return (np.nan, np.nan) if len(x) == 0 else (x[0], x[0])
    m = RNG.choice(x, size=(n, len(x))).mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))

def boot_diff_ci(a, b, n=N_BOOT, alpha=0.05):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    d = RNG.choice(b, (n, len(b))).mean(1) - RNG.choice(a, (n, len(a))).mean(1)
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))

def env_key(env): return env.split("_sw")[0]

def load():
    rows, curves = [], {}
    pats = [os.path.join(RES, "*", "sarsa_*_eps0.1", "seed*", "summary.json")]
    sarsa_dirs = sorted(glob.glob(pats[0]))
    cells = {}
    for p in sarsa_dirs:
        env = p.split(os.sep)[-4]; cfg = p.split(os.sep)[-3]
        cells.setdefault((env, cfg.replace("sarsa_", "")), None)
    files = list(sarsa_dirs)
    for env, cfg in cells:
        files += sorted(glob.glob(os.path.join(RES, env, "dqn_" + cfg, "seed*", "summary.json")))
    for p in files:
        d = os.path.dirname(p); s = json.load(open(p)); c = s["config"]
        env = c["env_id"] + (f"_sw{c['switch_every']}" if "gravities" in c else "")
        ev = pd.read_csv(os.path.join(d, "evals.csv"))
        T = c["total_timesteps"]
        last = ev[ev["step"] > (1 - configs.DIVERGENCE["final_window"]) * T]
        if len(last) == 0: last = ev.iloc[-3:]
        algo = sarsa.ALGO if sarsa.is_sarsa(c) else ("ddqn" if c["double"] else "dqn")
        rows.append(dict(env=env, algo=algo, lr=c["lr"], C=c["C"], seed=c["seed"], budget=T,
                         final_eval=float(last["eval_return"].mean()), bias_final=float(last["bias"].mean()),
                         max_abs_q=s["max_abs_q"], div_q=bool(s["q_exceeded"] or s["nan"]),
                         first_exceed=s["first_exceed_step"] if s["q_exceeded"] else np.nan,
                         nan=s["nan"], steps_done=s["steps_done"]))
        curves[(env, algo, c["lr"], c["C"], c["seed"])] = ev
    return pd.DataFrame(rows), curves

def table(runs):
    out = []
    for (env, lr, C), g in runs.groupby(["env", "lr", "C"]):
        a, b = g[g.algo == "dqn"], g[g.algo == "sarsa"]
        if len(a) == 0 or len(b) == 0: continue
        r = dict(env=env, lr=lr, C=C, budget=int(g.budget.iloc[0]), n_dqn=len(a), n_sarsa=len(b))
        for lab, x in (("dqn", a), ("sarsa", b)):
            lo, hi = boot_ci(x.final_eval)
            r[f"ret_{lab}"] = x.final_eval.mean(); r[f"ret_{lab}_lo"] = lo; r[f"ret_{lab}_hi"] = hi
            r[f"div_{lab}"] = x.div_q.mean(); r[f"ndiv_{lab}"] = int(x.div_q.sum())
            r[f"first_exceed_{lab}"] = x.first_exceed.median()
            r[f"maxq_{lab}"] = x.max_abs_q.median()
            nd = x[~x.div_q]
            r[f"bias_{lab}"] = nd.bias_final.median() if len(nd) else np.nan
        dlo, dhi = boot_diff_ci(a.final_eval, b.final_eval)
        r["ret_diff(sarsa-dqn)"] = b.final_eval.mean() - a.final_eval.mean()
        r["ret_diff_lo"], r["ret_diff_hi"] = dlo, dhi
        r["significant"] = bool(dlo > 0 or dhi < 0)
        out.append(r)
    return pd.DataFrame(out)

if __name__ == "__main__":
    runs, curves = load()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    runs.to_csv(os.path.join(OUT, "h5_sarsa_runs.csv"), index=False)
    t = table(runs)
    t.to_csv(os.path.join(OUT, sarsa.CSV_NAME), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(runs.groupby(["env", "algo"]).size())
    print(t[["env", "lr", "C", "n_dqn", "n_sarsa", "ret_dqn", "ret_sarsa", "ret_diff_lo", "ret_diff_hi", "significant",
             "div_dqn", "div_sarsa", "first_exceed_dqn", "first_exceed_sarsa", "maxq_dqn", "maxq_sarsa", "bias_dqn", "bias_sarsa"]]
          .to_string(float_format=lambda v: f"{v:.3g}"))
