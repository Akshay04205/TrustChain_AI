"""Generate and load deterministic synthetic DevOps incident examples."""
import csv
import random
from pathlib import Path

BASE = Path(__file__).parent
CSV_PATH = BASE / "incidents.csv"
HEADER = ["incident_id", "cpu", "memory", "error_rate", "latency_ms",
          "last_deploy_min", "db_metrics", "correct_action"]


def make_incident(i, rng=None):
    rng = rng or random.Random()
    kind = rng.choice(["bad_deploy", "memory_leak", "normal"])
    if kind == "bad_deploy":
        cpu, memory = rng.randint(70, 99), rng.randint(40, 70)
        error_rate, last_deploy, action = round(rng.uniform(8, 20), 1), rng.randint(1, 30), "ROLLBACK"
    elif kind == "memory_leak":
        cpu, memory = rng.randint(40, 75), rng.randint(85, 99)
        error_rate, last_deploy, action = round(rng.uniform(1, 6), 1), rng.randint(300, 1000), "RESTART"
    else:
        cpu, memory = rng.randint(10, 40), rng.randint(20, 60)
        error_rate, last_deploy, action = round(rng.uniform(0, 1.5), 1), rng.randint(200, 1500), "IGNORE"
    latency = max(10, int(cpu * 4 + error_rate * 20 + rng.randint(-30, 30)))
    db_metrics = rng.choice(["ok", "ok", "ok", "slow"])
    # Keep the original challenge's deliberately conflicting and missing examples.
    if rng.random() < 0.15:
        cpu = rng.randint(5, 25)
        error_rate = round(rng.uniform(10, 18), 1)
    if rng.random() < 0.10:
        db_metrics = "missing"
    return [f"INC-{i}", cpu, memory, error_rate, latency, last_deploy, db_metrics, action]


def generate(rows=300, seed=42):
    rng = random.Random(seed)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for index in range(1, rows + 1):
            writer.writerow(make_incident(index, rng))
    return CSV_PATH


def load_data():
    import pandas as pd
    if not CSV_PATH.exists():
        generate()
    frame = pd.read_csv(CSV_PATH)
    missing = set(HEADER) - set(frame.columns)
    if missing:
        raise ValueError(f"Training data is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("Training data contains no incidents")
    return frame


if __name__ == "__main__":
    print(f"Created {generate()}")
