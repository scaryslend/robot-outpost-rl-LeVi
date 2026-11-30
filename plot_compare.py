from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    steps = np.arange(10000, 100001, 10000)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")

    # 1. Бейзлайн (если есть папки runs/s7..s11)
    base_files = [Path("runs") / f"s{s}" / "training.csv" for s in (7, 8, 9, 10, 11)]
    if all(f.exists() for f in base_files):
        base_vals = np.stack([np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)[:, 1] for f in base_files])
        b_mean, b_std = base_vals.mean(axis=0), base_vals.std(axis=0, ddof=1)
        ax.plot(steps, b_mean, label="Baseline · Nature CNN (5 seeds)", color="#3453a0")
        ax.fill_between(steps, b_mean - b_std, b_mean + b_std, alpha=0.2, color="#3453a0")

    # 2. Твой Rainbow (подхватит все папки runs/rainbow_s*)
    rb_files = sorted(Path("runs").glob("rainbow_s*/training.csv"))
    rb_runs = [np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)[:, 1] for f in rb_files if len(np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2)) == 10]
    if rb_runs:
        rb_vals = np.stack(rb_runs)
        r_mean = rb_vals.mean(axis=0)
        ax.plot(steps, r_mean, label=f"Rainbow DQN ({len(rb_runs)} seed(s))", color="#d95f02", linewidth=2)
        if len(rb_runs) > 1:
            r_std = rb_vals.std(axis=0, ddof=1)
            ax.fill_between(steps, r_mean - r_std, r_mean + r_std, alpha=0.2, color="#d95f02")

    ax.set(xlabel="Training environment steps", ylabel="Mean evaluation return", ylim=(0, 100))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig("comparison.png", dpi=160)
    print(f"График сохранён в comparison.png (найдено запусков Rainbow: {len(rb_runs)})")