from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    seeds = (7, 8, 9, 10, 11)
    runs = [np.loadtxt(Path("runs") / f"s{seed}" / "training.csv",
                       delimiter=",", skiprows=1, ndmin=2) for seed in seeds]
    steps = np.arange(10000, 100001, 10000)
    if any(not np.array_equal(run[:, 0], steps) for run in runs):
        raise SystemExit("All five runs must reach 100,000 steps before plotting.")
    values = np.stack([run[:, 1] for run in runs])
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(steps, mean, label="DQN · Nature CNN (5 seeds)", color="#3453a0")
    ax.fill_between(steps, mean - std, mean + std, alpha=0.2,
                    label="±1 standard deviation", color="#3453a0")
    ax.set(xlabel="Training environment steps", ylabel="Mean evaluation return", ylim=(0, 100))
    ax.spines["bottom"].set_zorder(0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig("baseline.png", dpi=160)
    plt.close(fig)
