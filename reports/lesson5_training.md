# Обучение BC-моделей

## train_step

Шаг обучения в `code/train_bc.py`: обнуление градиентов, прямой проход, MSE между предсказанием и действием эксперта, обратный проход, шаг оптимизатора. Возвращается `loss.item()` для логов.

```python
optimizer.zero_grad()
pred = model(obs_batch)
loss = nn.functional.mse_loss(pred, action_batch)
loss.backward()
optimizer.step()
return loss.item()
```

Тест `pytest tests/test_train_step.py`: 2 passed (`test_returns_float_and_updates_weights`, `test_loss_decreases_over_steps`); полный вывод в `results/pytest_train_step.txt`, скриншот `screenshots/lesson5_01_train_step_test.png`.

## Модели

Модели `bc_1k` и `bc_10k` — готовые чекпоинты курса. Чекпоинты (`best.pt`, `last.pt`) и логи TensorBoard взяты из артефактов курса, которые раздаёт команда из README:

```bash
python3 scripts/download_artifacts.py --checkpoints bc_1k bc_10k
```

Файлы лежат в `logs/<exp>/checkpoints/`, логи TensorBoard — в `logs/<exp>/`. Для rollout используется `best.pt`.

Конфигурация, с которой обучены эти модели (по README курса: 100 эпох, batch 64, lr 1e-4, Adam, loss MSE, `train_bc.py` из этого репозитория):

```bash
python3 train_bc.py --train_dir dataset/train_1k  --eval_dir dataset/eval --exp_name bc_1k  --epochs 100 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
```

Значения loss ниже взяты из логов TensorBoard этих чекпоинтов.

## Сводная таблица loss

Источник — логи TensorBoard из артефактов курса и метаданные чекпоинтов (`best.pt`, `last.pt`).

| Метрика | bc_1k | bc_10k |
|---|---|---|
| Финальный train loss (эпоха 100) | 0.0017 | 0.0017 |
| Финальный eval loss (эпоха 100) | 0.0344 | 0.0182 |
| Лучший eval loss | 0.0340 | 0.0181 |
| Эпоха лучшего eval loss | 92 | 97 |
| Eval / train на эпохе 100 | 20.0 | 10.6 |

## TensorBoard

Оба эксперимента на одном графике (`screenshots/lesson5_05_tensorboard_losses.png`). Тот же график, построенный скриптом `code/plot_losses.py`: `results/loss_curves.png`.

- **train/loss:** кривые почти совпадают. Обе модели быстро падают за первые 20 эпох и доходят до 0.0017 к эпохе 100.
- **eval/loss:** у bc_10k loss ниже на всём протяжении: на эпохе 1 около 0.038 против 0.078 у bc_1k, на эпохе 20 около 0.021 против 0.043. К концу bc_10k выходит на 0.018, bc_1k на плато около 0.034.

Признаков переобучения нет: eval loss ни у одной модели не растёт к концу, финальное значение почти равно лучшему (0.0344 против 0.0340 и 0.0182 против 0.0181). Но разрыв между eval и train у bc_1k вдвое больше (20 раз против 10.6): при том же train loss она хуже обобщается на новые эпизоды. Больше данных даёт лучшее обобщение.

## Гипотеза о rollout

bc_10k покажет более высокий SR, чем bc_1k: у неё eval loss ниже почти в 2 раза, значит, на каждом шаге она ошибается реже. В closed-loop небольшие ошибки накапливаются за сотни шагов (compounding error), поэтому разница в SR может оказаться больше, чем разница в eval loss. Так как переобучения нет, `best.pt` и `last.pt` должны давать почти одинаковый результат. Ожидаю, что обе BC-модели не превзойдут RL-эксперта, который работает по privileged state.
