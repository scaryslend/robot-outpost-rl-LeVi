import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    steps = np.arange(10000, 100001, 10000)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")

    # 1. Эталон из baseline.csv (группируем по steps)
    base_path = Path("benchmark.csv")
    if base_path.exists():
        by_step = defaultdict(list)
        with base_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                by_step[int(row["steps"])].append(float(row["validation_mean_survival"]))

        b_steps = np.array(sorted(by_step.keys()))
        b_vals = np.array([by_step[s] for s in b_steps])  # shape: (10, num_seeds)
        b_mean = b_vals.mean(axis=1)
        b_std = b_vals.std(axis=1, ddof=1)

        ax.plot(b_steps, b_mean, label="Baseline · Nature CNN (5 seeds)", color="#3453a0")
        ax.fill_between(b_steps, b_mean - b_std, b_mean + b_std, alpha=0.2,
                        label="±1 standard deviation (Baseline)", color="#3453a0")

    # 2. Твой Rainbow по сидам 1, 2, 3
    rb_seeds = (1, 2, 3)
    rb_files = [Path("runs") / f"rainbow_s{s}" / "training.csv" for s in rb_seeds]
    if any(not f.exists() for f in rb_files):
        raise SystemExit("Сначала дождись окончания обучения для сидов 1, 2 и 3!")

    rb_runs = [np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2) for f in rb_files]
    if any(not np.array_equal(r[:, 0], steps) for r in rb_runs):
        raise SystemExit("Все три запуска должны дойти до 100 000 шагов.")

    rb_vals = np.stack([r[:, 1] for r in rb_runs])
    r_mean = rb_vals.mean(axis=0)
    r_std = rb_vals.std(axis=0, ddof=1)

    ax.plot(steps, r_mean, label="Rainbow DQN (seeds 1, 2, 3)", color="#d95f02", linewidth=2)
    ax.fill_between(steps, r_mean - r_std, r_mean + r_std, alpha=0.2,
                    label="±1 standard deviation (Rainbow)", color="#d95f02")

    ax.set(xlabel="Training environment steps", ylabel="Mean evaluation return", ylim=(0, 100))
    ax.spines["bottom"].set_zorder(0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig("rainbow_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Готово! Baseline (100k): {b_mean[-1]:.2f} ± {b_std[-1]:.2f} | Rainbow (100k): {r_mean[-1]:.2f} ± {r_std[-1]:.2f}")