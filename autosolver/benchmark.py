"""
Benchmark runner. NOT modified by the agent.
"""
import os
import sys
import time
import json
import numpy as np
import highspy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(SCRIPT_DIR, "instances", "train")
HOLDOUT_DIR = os.path.join(SCRIPT_DIR, "instances", "holdout")
LOG_FILE = os.path.join(SCRIPT_DIR, "logs", "experiments.jsonl")
TIMEOUT = 60  # generous for small LPs
SHIFT = 1.0   # smaller shift for fast solves (sub-second)


def solve_instance(mps_path, apply_config_fn):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(TIMEOUT))
    apply_config_fn(h)
    h.readModel(mps_path)

    start = time.perf_counter()
    h.run()
    elapsed = time.perf_counter() - start

    status = h.getModelStatus()
    obj = h.getInfoValue("objective_function_value")[1]

    return {"time": elapsed, "status": status.value, "objective": obj}


def shifted_geomean(times, shift=SHIFT):
    s = np.array(times) + shift
    return np.exp(np.mean(np.log(s))) - shift


def run_benchmark(instance_dir, label):
    # Import solver_config from the same directory as this script
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "solver_config", os.path.join(SCRIPT_DIR, "solver_config.py"))
    solver_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver_config)
    apply_config = solver_config.apply_config

    files = sorted(f for f in os.listdir(instance_dir) if f.endswith(('.mps', '.lp')))
    results = []
    for f in files:
        r = solve_instance(os.path.join(instance_dir, f), apply_config)
        r["instance"] = f
        results.append(r)

    times = [r["time"] for r in results]
    metric = shifted_geomean(times)

    return {
        "metric": round(metric, 6),
        "label": label,
        "n_instances": len(files),
        "n_optimal": sum(1 for r in results if r["status"] == 7),  # kOptimal
        "mean_time": round(np.mean(times), 6),
        "max_time": round(np.max(times), 6),
        "details": results,
    }


if __name__ == "__main__":
    os.makedirs(os.path.join(SCRIPT_DIR, "logs"), exist_ok=True)
    label = sys.argv[1] if len(sys.argv) > 1 else "manual"
    holdout = "--holdout" in sys.argv

    d = HOLDOUT_DIR if holdout else TRAIN_DIR
    result = run_benchmark(d, label)

    print(json.dumps({"metric": result["metric"], "n_optimal": result["n_optimal"],
                       "mean_time": result["mean_time"]}, indent=2))

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(result) + "\n")
