![KINESIS — Learning to Walk](docs/assets/banner.png)

# KINESIS

**Как научить виртуального человека ходить, не показывая ему ни одного шага?**

KINESIS — настольная лаборатория, где агент учится управлять суставами через пробы и ошибки в MuJoCo. За 1 001 472 решения PPO планарная модель научилась проходить в среднем **12,00 м за 12 секунд** на ровном полу. Для свободного 3D-тела пока подтверждён баланс.

![Python](https://img.shields.io/badge/Python-3.12-243342?style=flat-square) ![PyTorch](https://img.shields.io/badge/PyTorch-2.16-243342?style=flat-square) ![MuJoCo](https://img.shields.io/badge/MuJoCo-3.17-243342?style=flat-square) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-243342?style=flat-square) ![Reinforcement Learning](https://img.shields.io/badge/RL-PPO-327361?style=flat-square) [![Tests](https://img.shields.io/badge/Tests-pytest-243342?style=flat-square)](tests)

**Русский** · [English](README.en.md)　 /　 [Запуск](#start) · [Результаты](#results) · [Управление](#keys) · [Документация](#docs)

![Три стадии одной тренировки](docs/assets/animations/learning.gif)

| Случайные веса | Промежуточная политика | Планарная ходьба |
|:---:|:---:|:---:|
| 0 решений | 200 704 решения | 1 001 472 решения |

Одинаковый старт, три независимых мира. STOP фиксирует последнее состояние после падения. [Посмотреть итоговую походку крупнее](docs/assets/animations/walking.gif).

## 01 · О проекте

Чтобы сделать шаг, нужно ненадолго отказаться от надёжной опоры. Если нога коснётся земли слишком поздно, тело опрокинется. Если слишком рано, агент может застрять на месте. Сеть получает данные о положении, движении и контактах, а затем выбирает углы суставов. Положение таза меняют силы в симуляции. В модели нет мотора, который толкает корень вперёд.

## 02 · От падения до ходьбы

На 200 704 решениях агент уже держался почти весь эпизод. За 11,92 с он продвигался на 5,89 м, но редко выносил вторую стопу вперёд. Этот пример показывает, почему времени до падения недостаточно для оценки ходьбы.

В раннем эксперименте одна нога постоянно лидировала. После изменения бонуса появились частые короткие шаги. В итоговой функции награда за вынос зависит от расстояния между стопами и ограничена сверху. Момент отрыва, порядок действий приводов и ритм выбирает политика.

## 03 · Возможности

| Задача | Инструменты |
|---|---|
| Изучить физику | Два собственных MJCF, PD и прямой момент, коллайдеры, оси, силы |
| Обучить агента | PPO, векторные среды, curriculum, рандомизация, TensorBoard |
| Нарушить равновесие | Захват точки мышью, ветер, импульс, уклон, изменение трения и массы |
| Разобрать движение | Центр масс, площадь опоры, работа, графики, CSV и JSON |
| Сопоставить результаты | 2–4 политики, синхронные команды, шесть протоколов, MP4 |

## 04 · Галерея

| Playground | Analytics |
|:---:|:---:|
| ![Playground](docs/assets/screenshots/playground.png) | ![Analytics](docs/assets/screenshots/analytics.png) |
| **Training** | **Overview** |
| ![Training](docs/assets/screenshots/training.png) | ![Overview](docs/assets/screenshots/main.png) |

В окне обучения показаны отдельные среды оценки с последними весами. [Экран синхронного сравнения](docs/assets/screenshots/comparison.png).

## 05 · Как это работает

```mermaid
flowchart LR
    O[Наблюдение] --> A[Actor]
    A --> J[Приводы]
    J --> M[MuJoCo]
    M --> S[Новое состояние]
    S --> O
    S --> R[Награда]
    O --> V[Critic]
    R --> P[GAE и PPO]
    V --> P
    P -.-> A
    P -.-> V
```

## 06 · Физическая модель

![Пространственная модель с числом осей](docs/assets/diagrams/humanoid.png)

| Параметр | Planar | Humanoid |
|---|---:|---:|
| Тела без мира | 8 | 12 |
| Элементы joint с корнем | 9 | 22 |
| Свободные оси корня | 3 | 6 |
| Управляемые оси | 6 | 21 |
| Масса | 71,5 кг | 72 кг |
| Рост по оболочке | 1,77 м | 1,77 м |
| Физика / управление | 250 / 50 Гц | 250 / 50 Гц |

У 3D один freejoint даёт шесть степеней свободы. В 2D боковое движение исключено связью. [Инерция, размеры и пределы приводов](docs/physics.md).

## 07 · Нейронная сеть

Вход включает высоту таза, ориентацию корпуса, скорости, суставы, контакты, предыдущую команду, цель и профиль поверхности. Глобальная координата X скрыта. Actor выбирает нормализованные действия, Critic оценивает будущую награду. PPO позволяет несколько раз использовать собранные траектории, ограничивая стимул к резким изменениям политики.

```mermaid
flowchart LR
   N["42 / 87 inputs"] --> X["VecNormalize"]
   X --> A["H · Tanh → H · Tanh"]
   X --> B["H · Tanh → H · Tanh"]
   A --> C["Actor · 6 / 21"]
   B --> D["Critic · 1"]
```

H = 128 для Planar и 256 для Humanoid. В режиме просмотра выбирается среднее распределения с сохранённой нормализацией. [Подробно об обучении и GAE](docs/reinforcement_learning.md).

## 08 · Математическая модель

![Dynamics, PD, PPO, COM and work](docs/assets/diagrams/equations.png)

<details>
<summary>Исходные формулы LaTeX</summary>

```math
M(q)\dot v+c(q,v)=S^T\tau+J^Tf+Q_{\mathrm{ext}}
```

```math
\tau=\operatorname{clip}(K_p(q^*-q)-K_d\dot q,-\tau_{\max},\tau_{\max})
```

```math
r_t=\Delta t\sum_i w_i f_i
```

```math
L^{\mathrm{clip}}=\mathbb E_t[\min(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)]
```

```math
r_{\mathrm{COM}}=\frac{\sum_i m_i r_i}{\sum_i m_i},\qquad W=\int\sum_i|\tau_i\dot q_i|\,dt
```

</details>

M — матрица масс, S выбирает приводы, J связывает контакты со скоростями, f — реакции. Нейросеть задаёт q∗, PD вычисляет момент в пределах τₘₐₓ. Награда складывается из компонентов fᵢ за интервал Δt. В PPO ρ — отношение вероятностей действий новой и старой политики, Â — преимущество. Последняя строка определяет центр масс и абсолютную механическую работу, которая не измеряет метаболизм. [Разбор всех слагаемых](docs/reward_function.md).

## 09 · Программа обучения

| Этапы | Задачи |
|---|---|
| 1–2 | Баланс и перенос веса |
| 3–4 | Медленное движение и ходьба с целью 1 м/с |
| 5–7 | Переменная скорость, толчки и рельеф |

Переход зависит от независимой оценки. В демонстрации Planar обучение началось сразу с этапа 4. [Пороги и диапазоны](docs/curriculum.md).

<a id="results"></a>

## 10 · Результаты экспериментов

![Проверка политики в процессе обучения](docs/assets/plots/evaluation.png)

На графиках каждая точка — среднее шести проверочных эпизодов. Ниже отдельный тест на seed 81000–81099. Оценены три состояния **одного** запуска с seed обучения 7. Цель 1 м/с, ровный пол, горизонт 12 секунд.

| Решений PPO | Путь, м | Время, с | MAE, м/с | Падения | Успех |
|---|---:|---:|---:|---:|---:|
| [0](docs/results/initial.json) | −0,32 | 2,06 | 1,213 | 100/100 | 0/100 |
| [200 704](docs/results/early.json) | 5,89 | 11,92 | 0,506 | 2/100 | 0/100 |
| [1 001 472](docs/results/walker.json) | 12,00 | 12,00 | 0,077 | 0/100 | 100/100 |

Минимальная дистанция итоговой сети 11,46 м. Доля контакта слева 60,6%, справа 57,2%, двойная опора 17,8%, полёт 0,05%. Среднее скольжение 0,059 м/с, работа 2,62 кДж. Критерий требует пройти 10 м за полный эпизод, использовать обе ноги и уложиться в [пределы ошибки, полёта и скольжения](docs/curriculum.md).

**3D** · [Баланс](docs/results/balance.json) после 163 840 решений сохранялся 12 секунд в 20/20 эпизодов. На [переносе веса](docs/results/transfer.json) сеть оставалась почти неподвижной. При [прямом обучении ходьбе](docs/results/direct.json) после 753 664 решений средний путь 2,05 м, падения 20/20. Устойчивая 3D-ходьба пока не получена.

**Apple Silicon** · В [коротком benchmark](docs/results/benchmark.json) четырёх сред CPU показал 5 098 решений/с, MPS — 903. Основной запуск с оценкой и сохранениями занял 222 с. Длительность и результат зависят от машины и seed. [Протоколы и проверка устойчивости](docs/experiments.md).

<a id="start"></a>

## 11 · Быстрый запуск

Нужны Git и [uv](https://docs.astral.sh/uv/). Для записи видео установите FFmpeg с libx264. После установки приложение работает локально.

```bash
git clone https://github.com/Viete5/AIWalking.git
cd AIWalking
uv sync
uv run kinesis
```

Откроется планарная модель с опубликованными весами. В обзоре можно выбрать 3D-баланс или случайные действия. На Mac также доступен `Kinesis.command`.

## 12 · Собственное обучение

```bash
uv run kinesis train --preset smoke-test --run runs/tutorial
uv run kinesis train --resume runs/tutorial/step-2048.zip --steps 4096
uv run kinesis train --preset planar-fast --steps 1000000
uv run kinesis train --preset humanoid --device cpu --envs 8
uv run kinesis evaluate --checkpoint assets/policies/walker.npz --episodes 100
uv run kinesis compare --models assets/policies/early.npz assets/policies/walker.npz
uv run kinesis experiment --name impulse --steps 400000 --seeds 7 11 23
uv run kinesis record --checkpoint assets/policies/walker.npz --output demo.mp4
```

`--steps` задаёт дополнительные решения с округлением до целого rollout. Указывайте новое имя запуска. ZIP с оптимизатором загружайте только из доверенного источника. В репозитории поставляются NPZ для просмотра. Для GPU используйте `--device cuda` или `--device mps` после `uv run kinesis benchmark`.

<a id="keys"></a>

## 13 · Управление

| Ввод | Действие |
|---|---|
| Space, R, P | Пауза, сброс, толчок |
| F, C, V | Слежение, камера, визуальный режим |
| H, G, T, B | Панели, сетка, следы, анализ |
| F11, Esc | Полный экран, назад или выход |
| ЛКМ, ПКМ, колесо | Вращение, панорама, зум |
| Shift + ЛКМ | Приложить силу к выбранной точке |

## 14 · Архитектура

```mermaid
flowchart LR
    CLI --> Training
    CLI --> Lab
    Training --> Walker
    Walker --> MuJoCo
    Walker --> Reward
    Training --> Checkpoint
    Checkpoint --> Evaluation
    Checkpoint --> Lab
    Lab --> Walker
    Lab --> Analytics
    Analytics --> Export
```

Код в `src/kinesis`. Модели и веса в `assets`, YAML в `configs`. Обучение идёт в отдельном процессе. История сохраняется в `runs`, отчёты в `exports`. [Проверки](tests) запускаются командой `uv run pytest`.

<a id="docs"></a>

## 15 · Документация

[Руководство](docs/user_guide.md) · [Архитектура](docs/architecture.md) · [Физика](docs/physics.md) · [PPO](docs/reinforcement_learning.md) · [Награда](docs/reward_function.md) · [Этапы](docs/curriculum.md) · [Эксперименты](docs/experiments.md) · [Диагностика](docs/troubleshooting.md) · [Зависимости](docs/dependencies.md) · [План](IMPLEMENTATION_PLAN.md) · [Журнал](PROGRESS.md)

## 16 · Ограничения

Планарное тело не балансирует вбок. Шаги короткие, поза и расход работы не калиброваны по человеку. Выборки с частотой 50 Гц могут пропускать контактные пики. Устойчивость за пределами ровной поверхности и переносимость на реального робота не установлены. Продолжение начинает новые эпизоды, побитовая воспроизводимость не гарантируется.

## 17 · Дальнейшие планы

- [x] Планарная ходьба на 10 м и независимая оценка
- [x] Баланс свободного 3D-тела
- [ ] Устойчивая пространственная ходьба и повороты
- [ ] Восстановление после падения и сложные препятствия
- [ ] Бег и прыжки

## 18 · Научные источники

- Schulman et al. · [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) · 2017
- Schulman et al. · [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) · 2015
- Tobin et al. · [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907) · 2017
- [MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html) · [Gymnasium](https://gymnasium.farama.org/api/env/) · [SB3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) · [PyTorch](https://pytorch.org/)

## 19 · Автор

**[Дамир Фатхутдинов](https://github.com/Viete5)** · НИЯУ МИФИ · Программная инженерия
