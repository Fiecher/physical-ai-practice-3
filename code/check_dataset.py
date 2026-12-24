"""Проверка LeRobot-датасета без самого lerobot: только meta/ и data/ (pandas + pyarrow).

Запуск:
    python3 check_dataset.py dataset/train_1k dataset/train_10k dataset/eval
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def check(root: str):
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    df = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    ep = pd.read_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    action = np.stack(df["action"].values)
    state = np.stack(df["observation.state"].values)
    lengths = ep["length"]

    print(f"== {root.name}")
    print(f"  версия формата: {info['codebase_version']} | fps: {info['fps']}")
    print(f"  эпизодов: {df['episode_index'].nunique()} (в meta: {info['total_episodes']})")
    print(f"  кадров: {len(df)} (в meta: {info['total_frames']})")
    print(f"  длина эпизода: средняя {lengths.mean():.1f}, мин {lengths.min()}, макс {lengths.max()}")
    print(f"  action: {action.shape} {action.dtype} | state: {state.shape} {state.dtype}")
    feats = info["features"]
    print("  image:", feats["observation.images.front"]["dtype"], feats["observation.images.front"]["shape"])
    print(f"  action суставов в [{action[:, :7].min():.2f}, {action[:, :7].max():.2f}], "
          f"гриппер принимает значения от {action[:, 7].min():.0f} до {action[:, 7].max():.0f}")
    assert len(df) == info["total_frames"] and df["episode_index"].nunique() == info["total_episodes"]


if __name__ == "__main__":
    for path in sys.argv[1:] or ["dataset/train_1k", "dataset/train_10k", "dataset/eval"]:
        check(path)
