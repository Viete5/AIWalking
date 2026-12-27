# Зависимости и источники

Проверенные сборки фиксирует [uv.lock](../uv.lock), локальные замеры и версии указаны в [benchmark.json](results/benchmark.json). Лицензии пакетов распространяются на соответствующие пакеты. Для самого кода проекта лицензия не выбрана.

| Компонент | Назначение | Лицензия основного проекта |
|---|---|---|
| [Python](https://www.python.org/) | Интерпретатор | PSF |
| [MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html) | Динамика и рендер | Apache-2.0 |
| [Gymnasium](https://gymnasium.farama.org/api/env/) | Контракт среды | MIT |
| [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html) | PPO, VecEnv | MIT |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | Нейросети | BSD-3-Clause и условия компонентов сборки |
| [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [psutil](https://github.com/giampaolo/psutil) | Массивы, интервалы, память | BSD-3-Clause и уведомления компонентов |
| [GLFW](https://www.glfw.org/docs/latest/intro_guide.html), [pyGLFW](https://github.com/FlorianRhiem/pyGLFW) | Окно и ввод | zlib/libpng, MIT |
| [Dear ImGui](https://github.com/ocornut/imgui), [ImGui Bundle](https://github.com/pthom/imgui_bundle) | Интерфейс | MIT и лицензии включённых библиотек |
| [PyOpenGL](https://pyopengl.sourceforge.net/) | Графический API | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org/stable/project/license.html) | Графики, отчёты, доступ к шрифту | Matplotlib License |
| [DejaVu Sans](https://dejavu-fonts.github.io/License.html) | Кириллица из пакета Matplotlib | Bitstream Vera и условия DejaVu |
| [Pillow](https://python-pillow.org/) | Кадры | MIT-CMU |
| [TensorBoard](https://github.com/tensorflow/tensorboard) | Журнал обучения | Apache-2.0 |
| [PyYAML](https://pyyaml.org/), [pytest](https://pytest.org/), [Ruff](https://docs.astral.sh/ruff/) | Конфигурация и проверки | MIT |
| [uv](https://docs.astral.sh/uv/) | Окружение | MIT или Apache-2.0 |
| [FFmpeg](https://ffmpeg.org/legal.html) | Отдельный процесс для видео | LGPL либо GPL по составу сборки, libx264 требует соответствующей сборки |

Точное содержание сторонних уведомлений зависит от платформы и wheel. Используйте LICENSE и METADATA установленных дистрибутивов. Репозиторий не включает бинарные зависимости или файлы шрифтов. Геометрия, код генерации, веса и иллюстрации созданы в рамках KINESIS.
