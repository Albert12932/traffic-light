# Управление светофором при помощи обучения с подкреплением

Курсовая работа по нейронным сетям. В симуляции перекрёстка сравниваются таймер, табличное Q-обучение и нейросетевое Q-обучение. Основные метрики — средняя суммарная очередь и среднее время ожидания проехавших машин.

- `traffic_light.py` — симулятор, обучение и проверка светофоров.
- `traffic_light_analysis.ipynb` — эксперименты, графики и подробные таблицы.
- `report_experiments.py` — кривые обучения, замеры времени и отбор чекпойнта.
- `checkpoints/neural_qmax5.npz` — веса лучшей среди пяти сетей на валидации при `Qmax = 5`.

## Запуск

Из папки проекта запусти JupyterLab. Команда использует Python 3.12 и устанавливает зависимости через `uv`.

```sh
uv run --python 3.12 --with numpy==2.0.2 --with pandas==2.2.3 --with matplotlib==3.9.4 --with jupyterlab==4.3.5 --with ipykernel==6.29.5 jupyter lab traffic_light_analysis.ipynb
```

Для пересчёта результатов выполни все ячейки сверху вниз. Настройки экспериментов находятся в первой ячейке с кодом. В файле сохранены графики и таблицы для просмотра.

Для базового сравнения в терминале достаточно одной команды.

```sh
uv run --python 3.12 --with numpy==2.0.2 python traffic_light.py
```

## Дополнительные эксперименты

Кривые обучения и замеры для отчета можно воспроизвести следующей командой. Результаты, включая выбранный чекпойнт, сохраняются в указанную папку.

```sh
uv run --python 3.12 --with numpy==2.0.2 --with matplotlib==3.9.4 python report_experiments.py --output-dir /tmp/traffic-light-report
```

Сохраненные веса можно загрузить и проверить без повторного обучения.

```python
import numpy as np
import traffic_light as model

qmax, policy = model.load_neural_checkpoint("checkpoints/neural_qmax5.npz")
arrivals = np.random.default_rng(model.TEST_SEED).poisson(
    model.FLOW, (model.HORIZON, model.TEST_EPISODES, 2)
)
limits = model.max_red_for_flow(model.FLOW, model.CAPACITY)
print(model.evaluate(policy, qmax, arrivals, max_red=limits))
```
