"""График train/eval loss из логов TensorBoard (events.out.tfevents*).

Запуск:
    python3 plot_losses.py --bc_1k logs/bc_1k --bc_10k logs/bc_10k --out results/loss_curves.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load(log_dir):
    ea = EventAccumulator(log_dir)
    ea.Reload()
    return {tag: {e.step: e.value for e in ea.Scalars(tag)} for tag in ("train/loss", "eval/loss")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bc_1k", required=True)
    p.add_argument("--bc_10k", required=True)
    p.add_argument("--out", default="loss_curves.png")
    args = p.parse_args()

    runs = {"bc_1k": load(args.bc_1k), "bc_10k": load(args.bc_10k)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tag in zip(axes, ("train/loss", "eval/loss")):
        for name, series in runs.items():
            ax.plot(list(series[tag]), list(series[tag].values()), label=name)
        ax.set_title(tag)
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)

    for name, s in runs.items():
        ev, tr = s["eval/loss"], s["train/loss"]
        best = min(ev, key=ev.get)
        last = max(ev)
        print(f"{name}: best eval {ev[best]:.4f} (epoch {best}) | final eval {ev[last]:.4f} | "
              f"final train {tr[last]:.4f} | eval/train = {ev[last] / tr[last]:.1f}")


if __name__ == "__main__":
    main()
