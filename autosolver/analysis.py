"""Plot experiment progress from logs."""
import json
import os
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(SCRIPT_DIR, "logs", "experiments.jsonl")

with open(LOG_FILE) as f:
    exps = [json.loads(line) for line in f]

train = [e for e in exps if not e["label"].startswith("holdout")]
holdout = [e for e in exps if e["label"].startswith("holdout")]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(len(train)), [e["metric"] for e in train], "o-", label="train", ms=4)
if holdout:
    # Place holdout points at their corresponding experiment numbers
    ax.plot([int(e["label"].split("_")[1]) for e in holdout],
            [e["metric"] for e in holdout], "s-", label="holdout", ms=6)

best = min(e["metric"] for e in train)
ax.axhline(train[0]["metric"], color="gray", ls="--", alpha=0.5,
           label=f"baseline: {train[0]['metric']:.4f}")
ax.axhline(best, color="green", ls="--", alpha=0.5, label=f"best: {best:.4f}")
ax.set_xlabel("Experiment")
ax.set_ylabel("Shifted geometric mean (s) — lower is better")
ax.set_title("AutoSolve Progress")
ax.legend()
plt.tight_layout()
out_path = os.path.join(SCRIPT_DIR, "progress.png")
plt.savefig(out_path, dpi=150)
print(f"Saved progress.png — baseline: {train[0]['metric']:.4f}, best: {best:.4f}")
