"""
Quick end-to-end check (~1-2 min): every environment, hard/soft, DQN/DDQN, short budgets.
Writes to smoke_results/ (never mixed with real results). Run after installing:

  python smoke_test.py
"""

import json
import os
import shutil
import sys

import train
import sarsa

OUT = "smoke_results"
CASES = [
    ["--env", "CartPole-v1", "--target", "hard", "--C", "10", "--double", "0"],
    ["--env", "CartPole-v1", "--target", "soft", "--tau", "0.01", "--double", "1"],
    ["--env", "Acrobot-v1", "--target", "hard", "--C", "100", "--double", "1"],
    ["--env", "LunarLander-v3", "--target", "soft", "--tau", "0.1", "--double", "0"],
    ["--env", "CartPole-NS", "--target", "hard", "--C", "100", "--switch-every", "2000"],
    ["--env", "FrozenLake-v1", "--target", "hard", "--C", "100", "--double", "1"],
    ["--env", "InvertedPendulum-v5", "--target", "hard", "--C", "100"],
    ["--env", "HalfCheetah-v5", "--target", "soft", "--tau", "0.01", "--double", "1"],
    sarsa.SMOKE_CASE,
    ["--algo", "pqn", "--norm", "layer", "--env", "CartPole-v1"],
    ["--algo", "pqn", "--norm", "none", "--env", "HumanoidStandup-v5"],
]


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    ok = True
    for c in CASES:
        args = train.parse_args(c + ["--total-timesteps", "6000", "--out", OUT, "--quiet", "--seed", "123"])
        cfg = train.build_config(args)
        cfg["learning_starts"] = 500
        cfg["eval_every"] = 3000
        if cfg["algo"] == "pqn":
            import pqn
            s = pqn.run(cfg, out_root=OUT, verbose=False)
        else:
            s = train.run(cfg, out_root=OUT, verbose=False)
        d = os.path.join(OUT, s["run_name"])
        files = all(os.path.exists(os.path.join(d, f)) for f in ["episodes.csv", "evals.csv", "summary.json"])
        # (1000-step MuJoCo episodes may not finish in 6000 steps with 32 parallel PQN envs)
        good = files and s["grad_steps"] > 0 and (s["n_episodes"] > 0 or cfg["algo"] == "pqn")
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {s['run_name']:55s} {s['steps_per_second']:6.0f} steps/s  "
              f"grad steps {s['grad_steps']}")
    # the exact command lines that launch.py builds (DQN and PQN) must be accepted by train.py
    import subprocess
    import launch
    for r in [dict(env_id="CartPole-v1", lr=1e-3, target="hard", C=10, tau=1.0, double=0, eps_frac=0.1, seed=5),
              dict(env_id="CartPole-v1", algo="pqn", norm="layer", lr=1e-3, target="none", C=0, tau=0.0,
                   double=0, eps_frac=0.1, seed=5)]:
        rc = subprocess.call(launch.cmd_for(dict(r, total_timesteps=3000), OUT) + ["--quiet"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ok &= rc == 0
        print(f"{'PASS' if rc == 0 else 'FAIL'}  launcher command for {r.get('algo', 'dqn').upper()}")
    # exploration length is fixed in env steps: a different budget must not change it
    import configs
    dec = []
    for T in (None, 300_000, 1_000_000):
        extra = [] if T is None else ["--total-timesteps", str(T)]
        c = train.build_config(train.parse_args(["--env", "CartPole-v1"] + extra))
        dec.append(int(c["eps_frac"] * c["total_timesteps"]))
    same = len(set(dec)) == 1 and dec[0] == configs.ENVS["CartPole-v1"]["eps_decay_steps"]
    ok &= same
    print(f"{'PASS' if same else 'FAIL'}  exploration lasts {dec[0]} env steps for budgets 150k / 300k / 1M")
    # determinism: same seed -> identical episode returns
    args = train.parse_args(CASES[0] + ["--total-timesteps", "3000", "--out", OUT + "_det", "--quiet", "--seed", "7"])
    r1 = open(os.path.join(OUT + "_det", train.run(train.build_config(args), OUT + "_det", False)["run_name"],
                           "episodes.csv")).read()
    r2 = open(os.path.join(OUT + "_det", train.run(train.build_config(args), OUT + "_det", False)["run_name"],
                           "episodes.csv")).read()
    det = r1 == r2
    ok &= det
    print(f"{'PASS' if det else 'FAIL'}  same seed gives identical results")
    shutil.rmtree(OUT + "_det", ignore_errors=True)
    print("ALL GOOD" if ok else "SOMETHING FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
