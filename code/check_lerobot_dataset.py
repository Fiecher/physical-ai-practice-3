"""Проверка LeRobot-датасета через API LeRobot (Урок 4).

Запуск (из корня проекта, где лежит collect_data.py):
    python3 check_lerobot_dataset.py dataset/test_5
"""
import sys

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main(root: str):
    ds = LeRobotDataset(repo_id="local/practice3", root=root, video_backend="torchcodec")
    sample = ds[0]
    img = sample["observation.images.front"]

    print(f"датасет:           {root}")
    print(f"версия формата:    {ds.meta.info['codebase_version']}")
    print(f"эпизодов:          {ds.meta.total_episodes}")
    print(f"кадров:            {ds.meta.total_frames}")
    print(f"fps:               {ds.fps}")
    print(f"ключи кадра:       {sorted(k for k in sample.keys() if k.startswith(('observation', 'action')))}")
    print(f"изображение:       {tuple(img.shape)} {img.dtype} [{img.min():.2f}, {img.max():.2f}]")
    print(f"observation.state: {tuple(sample['observation.state'].shape)} {sample['observation.state'].dtype}")
    print(f"action:            {tuple(sample['action'].shape)} {sample['action'].dtype}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dataset/test_5")
