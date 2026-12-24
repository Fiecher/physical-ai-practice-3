"""Просмотр одного эпизода из .npz (Урок 3).

Запуск:
    python3 visualize_episode.py dataset/demo/episode_0000.npz
    python3 visualize_episode.py dataset/demo/episode_0000.npz --steps 0 10 20 --out episode_frames.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")  # без окна: рисуем сразу в файл
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description="Визуализация эпизода .npz")
    p.add_argument("path", nargs="?", default="dataset/demo/episode_0000.npz")
    p.add_argument("--steps", type=int, nargs="+", default=[0, 10, 20])
    p.add_argument("--out", default="episode_frames.png")
    args = p.parse_args()

    data = np.load(args.path)
    obs, actions = data["obs"], data["actions"]  # (T,84,84,3) uint8, (T,8) float32

    print("keys:", list(data.keys()))
    print("obs:", obs.shape, obs.dtype)
    print("actions:", actions.shape, actions.dtype)
    if "success" in data:
        print("success:", int(data["success"]))

    # эпизод может быть короче заданных шагов; последний кадр показываем всегда
    last = len(obs) - 1
    steps = sorted({s for s in args.steps if s <= last} | {last})

    fig, axes = plt.subplots(1, len(steps), figsize=(3.2 * len(steps), 4.2))
    for ax, t in zip(np.atleast_1d(axes), steps):
        a = actions[t]
        ax.imshow(obs[t])
        ax.axis("off")
        ax.set_title(f"step {t}")
        ax.text(0.5, -0.04,
                "joints: " + " ".join(f"{v:+.2f}" for v in a[:7]) + f"\ngripper: {a[7]:+.2f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=7, family="monospace")
        print(f"step {t:3d} | gripper {a[7]:+.2f} | action {np.round(a, 2)}")

    fig.suptitle(f"{args.path}: {len(obs)} шагов")
    fig.tight_layout()
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
