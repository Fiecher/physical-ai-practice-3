# Сбор датасетов

В `code/collect_data.py` дописаны две части `LeRobotWriter`:

- `features` — схема датасета: `observation.state` (8 значений, float32), `action` (8 значений, float32), `observation.images.front` (видео 84×84×3);
- `frame` — словарь одного шага: состояние и действие в float32, кадр в uint8 и текст задачи «Pick up the cube and place it in the target».

Тест `pytest tests/test_lerobot_writer.py`: 2 passed (`test_writer_produces_loadable_dataset`, `test_training_dataset_reads_lerobot`); полный вывод в `results/pytest_lerobot_writer.txt`, скриншот `screenshots/lesson4_01_lerobot_writer_test.png`.

Пробный датасет `test_5` (5 эпизодов, seed 42, `--only_success`, формат LeRobot) собран командой

```bash
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 5 --save_dir dataset/test_5 --seed 42 --format lerobot --only_success
```

и проверен через API LeRobot скриптом `code/check_lerobot_dataset.py` (вывод в `results/test_5_check.txt`, строки лога сбора в `results/collect_test_5.txt`): 5 эпизодов, 257 кадров, fps 20; кадр приходит как тензор (3, 84, 84) float32 со значениями в [0, 1] (декодируется из видео), состояние (8,) float32, действие (8,) float32. Скриншот: `screenshots/lesson4_02_test_5_dataset_check.png`.

## Итоговые датасеты

Числа ниже получены скриптом `code/check_dataset.py` (вывод целиком в `results/dataset_check.txt`).

| Датасет | seed | Эпизоды | Кадры | Средняя длина | fps | Откуда |
|---|---|---|---|---|---|---|
| test_5 | 42 | 5 | 257 | 51.4 | 20 | собран сама (пробный): 5 попыток, SR опорной политики 100%, 123 с |
| train_1k | 42 | 1 000 | 44 670 | 44.7 | 20 | собран сама командой урока 4 |
| train_10k | 43 | 10 000 | 456 149 | 45.6 | 20 | готовый датасет курса (`scripts/download_artifacts.py`) |
| eval | 100 | 200 | 9 299 | 46.5 | 20 | собран сама командой урока 4 |

Схема у всех трёх одинаковая: `observation.state` (8, float32), `action` (8, float32), `observation.images.front` (видео 84×84×3), формат LeRobot v3.0. Действия суставов лежат в [−1, 1], гриппер принимает значения −1 и +1. Число эпизодов и кадров в данных совпадает с `meta/info.json`.

Команды сбора:

```bash
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1000 --save_dir dataset/train_1k --seed 42 --format lerobot --only_success
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200 --save_dir dataset/eval --seed 100 --format lerobot --only_success
```

`train_10k` не собирался, это готовый датасет курса:

```bash
python3 scripts/download_artifacts.py --datasets train_10k
```

У каждого датасета свой seed (42, 100, 43), поэтому начальные расстановки куба в train и eval не пересекаются. В датасет записываются только успешные эпизоды (`--only_success`), поэтому число попыток может быть больше числа эпизодов.

Проверка всех трёх датасетов (эпизоды, кадры, длины, формы): `results/dataset_check.txt`.
