"""
Run a stage of the experiment grid in parallel, with resume, sharding and time estimates.

  python launch.py --stage pilot --workers 4
  python launch.py --stage hard --dry-run            # how many runs, how long?
  python launch.py --stage hard --workers 8 --shard 0/3   # teammate 1 of 3
  python launch.py --stage hard soft --env CartPole-v1    # several stages, one env

Completed runs (summary.json present) are skipped, so you can stop with Ctrl-C and
relaunch at any time. Each run's stdout goes to logs/<run_name>.log.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import configs
import sarsa

HERE = os.path.dirname(os.path.abspath(__file__))
# Rough speeds (env steps / second / core) used only if no completed runs exist yet.
PILOT_OUT = "results_pilot"   # pilot runs never mix with evaluation results
# Speeds measured on the reference machine (env steps / second / core), used until runs of that
# (env, algorithm) have been measured on YOUR machine; then they are rescaled to your machine.
FALLBACK_SPS = {"CartPole-v1": 1100, "Acrobot-v1": 800, "LunarLander-v3": 700,
                "CartPole-NS": 1100, "FrozenLake-v1": 1100, "InvertedPendulum-v5": 1220,
                "HalfCheetah-v5": 1215, "HumanoidStandup-v5": 530}
FALLBACK_PQN_SPS = {"CartPole-v1": 8200, "Acrobot-v1": 6000, "LunarLander-v3": 5500,
                    "CartPole-NS": 8200, "FrozenLake-v1": 7000, "InvertedPendulum-v5": 5870,
                    "HalfCheetah-v5": 3470, "HumanoidStandup-v5": 450}


def measured_sps(out):
    """Median steps/second per env from completed runs (pilot runs count too)."""
    by_env = defaultdict(list)
    paths = glob.glob(os.path.join(out, "**", "summary.json"), recursive=True)
    paths += glob.glob(os.path.join(PILOT_OUT, "**", "summary.json"), recursive=True)
    for p in paths:
        try:
            s = json.load(open(p))
            by_env[(s["config"]["env_id"], s["config"].get("algo", "dqn"))].append(s["steps_per_second"])
        except Exception:
            pass
    return {e: sorted(v)[len(v) // 2] for e, v in by_env.items()}


def estimate(runs, out, workers):
    meas = measured_sps(out)
    # how fast is this machine relative to the reference machine? (median over measured DQN envs)
    ratios = [v / FALLBACK_SPS[e] for (e, a), v in meas.items() if a == "dqn" and e in FALLBACK_SPS]
    machine = sorted(ratios)[len(ratios) // 2] if ratios else 1.0
    per_env = defaultdict(lambda: [0, 0.0])
    for r in runs:
        env, algo = r["env_id"], r.get("algo", "dqn")
        ref = FALLBACK_PQN_SPS if algo == "pqn" else FALLBACK_SPS
        sps = meas.get((env, algo), ref[env] * machine)
        T = r.get("total_timesteps", configs.ENVS[env]["total_timesteps"])
        key = f"{env} ({algo.upper()})"
        per_env[key][0] += 1
        per_env[key][1] += T / sps
    total = sum(v[1] for v in per_env.values())
    for env, (n, sec) in sorted(per_env.items()):
        print(f"  {env:28s} {n:5d} runs  ~{sec / n / 60:5.1f} min/run  ~{sec / 3600:6.1f} core-hours")
    print(f"  TOTAL: {len(runs)} runs, ~{total / 3600:.1f} core-hours "
          f"-> ~{total / 3600 / workers:.1f} h wall-clock with {workers} workers")
    return total


def cmd_for(r, out):
    c = [sys.executable, os.path.join(HERE, "train.py"), "--env", r["env_id"], "--lr", str(r["lr"]),
         "--target", r["target"], "--C", str(r["C"]), "--tau", str(r["tau"]),
         "--double", str(r["double"]), "--eps-frac", str(r["eps_frac"]),
         "--seed", str(r["seed"]), "--out", out]
    if r.get("algo", "dqn") == "pqn":
        c += ["--algo", "pqn", "--norm", r.get("norm", "layer")]
    c += sarsa.cli_args(r)
    if "total_timesteps" in r:
        c += ["--total-timesteps", str(r["total_timesteps"])]
    if "switch_every" in r:
        c += ["--switch-every", str(r["switch_every"])]
    if "eps_end" in r:
        c += ["--eps-end", str(r["eps_end"])]
    return c


def is_done(r, out):
    """Complete AND run with the current budget (so changing configs.py triggers a rerun)."""
    p = os.path.join(out, configs.run_name(r), "summary.json")
    if not os.path.exists(p):
        return False
    try:
        return json.load(open(p))["config"]["total_timesteps"] == r.get(
            "total_timesteps", configs.ENVS[r["env_id"]]["total_timesteps"])
    except Exception:
        return False


def preflight():
    """Fail fast, with the real error, if this Python cannot run train.py."""
    code = "import torch, gymnasium, numpy, pandas; gymnasium.make('CartPole-v1'); print('ok')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=HERE)
    if r.returncode != 0:
        print(f"\nPREFLIGHT FAILED with this Python: {sys.executable}\n")
        print((r.stdout + r.stderr).strip()[-2000:])
        print("\nMost likely the virtual environment is not active. Activate it and retry:\n"
              "  Linux/macOS : source .venv/bin/activate\n"
              "  Windows     : .venv\\Scripts\\Activate.ps1\n"
              "then: pip install -r requirements.txt  and  python smoke_test.py")
        sys.exit(1)


def tail(path, n=25):
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(no log)"


def run_one(r, out, logdir):
    name = configs.run_name(r)
    log = os.path.join(logdir, name + ".log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd_for(r, out), stdout=f, stderr=subprocess.STDOUT, cwd=HERE)
    return name, rc, time.time() - t, log


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", nargs="+", required=True, choices=configs.STAGES)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--shard", default="0/1", help="i/n: run only every n-th job starting at i")
    p.add_argument("--env", default=None, help="only this environment")
    p.add_argument("--out", default=None, help="default: results/ (results_pilot/ for pilot stages)")
    p.add_argument("--logs", default="logs")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    if a.out is None:
        a.out = PILOT_OUT if all(s.startswith("pilot") for s in a.stage) else "results"
    runs = [r for s in a.stage for r in configs.stage_runs(s)]
    if a.env:
        runs = [r for r in runs if r["env_id"] == a.env]
    i, n = map(int, a.shard.split("/"))
    runs = runs[i::n]
    todo = [r for r in runs if not is_done(r, a.out)]

    print(f"Output: {a.out}/   Stages {a.stage} shard {a.shard}: {len(runs)} runs, {len(runs) - len(todo)} already done, "
          f"{len(todo)} to run.")
    estimate(todo, a.out, a.workers)
    if a.dry_run or not todo:
        return
    preflight()

    done, failed, t0 = 0, [], time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:   # threads just wait on subprocesses
        futs = [ex.submit(run_one, r, a.out, a.logs) for r in todo]
        try:
            for f in as_completed(futs):
                name, rc, dt, log = f.result()
                done += 1
                if rc != 0:
                    failed.append(name)
                    if len(failed) == 1:   # show the actual error once
                        print(f"\n----- first failure: {log} -----\n{tail(log)}-----\n", flush=True)
                    if len(failed) >= 5 and len(failed) == done:
                        print("The first 5 runs all failed: stopping. Fix the error above and relaunch.")
                        for g in futs:
                            g.cancel()
                        ex.shutdown(wait=False, cancel_futures=True)
                        sys.exit(1)
                el = time.time() - t0
                eta = el / done * (len(todo) - done)
                print(f"[{done}/{len(todo)}] {'OK  ' if rc == 0 else 'FAIL'} {name}  ({dt:.0f}s)  "
                      f"elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)
        except KeyboardInterrupt:
            print("Interrupted -- completed runs are kept; relaunch to resume.")
            for f in futs:
                f.cancel()
            raise
    if failed:
        print(f"{len(failed)} runs FAILED (see {a.logs}/<run>.log):")
        for nm in failed:
            print("   ", nm)


if __name__ == "__main__":
    main()
