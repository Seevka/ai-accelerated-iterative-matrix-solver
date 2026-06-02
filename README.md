d# AI-кероване налаштування параметрів МГЛД-розв'язувача

Цей репозиторій реалізує науково-сильний бенчмарк автоматичного вибору
параметрів регуляризації **(m, k)** для ітераційної схеми **матричного
гіллястого ланцюгового дробу (МГЛД)**, що розв'язує матричне рівняння

$$A_3 X^3 + A_2 X^2 + A_1 X + A_0 = 0, \qquad X, A_i \in \mathbb{R}^{d \times d}.$$

Базою є оригінальний скрипт В. Недашковського з фіксованим
прикладом і параметрами **m=27, k=26**. Тут ми:

1. Рефакторували солвер у чисту функцію та довели **точне відтворення**
   оригінальних результатів (тести у `tests/test_repro.py`).
2. Згенерували корпус **2000** випадкових рівнянь з відомим коренем X*
   (обернена задача) + 50 OOD-інстансів.
3. Побудували референсний **оракул** (m\*, k\*) щільною сіткою + Нелдером-Мідом.
4. Реалізували **17 стратегій** вибору (m, k) з єдиним інтерфейсом `pick(inst) → (m, k)`
   (13 базових класів стратегій плюс чотири додаткові фіксовані пари (m, k)):
   - **Базові / фіксовані:** `Naive` (m=1.4, k=1.0 — закоментована альтернатива з оригіналу),
     `Original` (m=27, k=26 — з статті), `MeanPredictor`, `Heuristic`.
   - **Класичний пошук (бюджет 25 викликів солвера на інстанс):**
     `GridSearch`, `RandomSearch`, `NelderMead`, `BayesOpt` (`scikit-optimize`).
   - **Машинне навчання:** `kNN`, `EnsembleClassif` (kNN+RF+GBM),
     **`SurrogateMLP`** (PyTorch).
   - **Reinforcement Learning:** **`RL_SAC`** (SAC зі Stable-Baselines3 у
     Gymnasium-середовищі `MatrixMCFEnv`).
  - **Референсний орієнтир:** `Oracle` (найкращі знайдені m\*, k\* з оракульного файлу).
5. Провели **13 експериментів** E1-E13 і збудували публікаційні графіки.

## Структура

```
mcf_rl/
  solver.py           # чисто-функційний рефакторинг МГЛД
  original_repro.py   # обгортка для відтворення статті
  generator.py        # обернена задача: інстанси з відомим X*
  oracle.py           # сітка + Нелдер-Мід → (m*, k*)
  features.py         # ~64 ознаки на інстанс (норми, обумовленість, власні числа)
  surrogate.py        # MLP-сурогат (PyTorch)
  env.py              # Gymnasium MatrixMCFEnv для RL
  strategies.py       # 17 стратегій з єдиним інтерфейсом pick(inst) → (m, k)
  experiments.py      # E1-E13
scripts/
  check_repro.py      # перевірка відтворення
  gen_pilot.py        # пілот 50 інстансів
  gen_corpus.py       # повний корпус 2000 + 50 OOD
  run_oracle.py       # оракул на повному корпусі
  oracle_timing.py    # вимір часу одного оракула
  oracle_explore.py   # дослідницький дамп сітки
  compare_strategies.py
  train_surrogate.py  # навчання MLP
  train_rl.py         # навчання SAC
  run_experiments.py  # E1-E13 → results/*.csv
  make_plots.py       # results/ → figures/*.png
tests/
  test_repro.py
data/         # корпуси та оракул (.npz)
models/       # surrogate.pt, sac_final.zip, best_model.zip
results/      # E1..E13 .csv
figures/      # графіки .png
run_all.py    # майстер-скрипт
```

## Швидкий старт

```powershell
# Один раз: встановити залежності
python -m pip install numpy scipy torch stable-baselines3 gymnasium `
                       scikit-optimize scikit-learn matplotlib pandas seaborn

# Запустити весь pipeline (відтворення → корпус → оракул → MLP → SAC → E1-E13 → графіки)
$env:PYTHONPATH = (Get-Location).Path
python run_all.py
```

Кожен крок **ідемпотентний**: повторний запуск пропускає вже готові артефакти.

### Часткові запуски

```powershell
python run_all.py --only repro_test,gen_corpus
python run_all.py --skip train_rl              # без SAC
python run_all.py --only experiments,plots     # лише після підготовки
```

Параметри керування ресурсами через змінні середовища:

```powershell
$env:ORACLE_WORKERS = "8"      # процесів для оракула
$env:RL_STEPS = "200000"       # кроків SAC (типово 200k)
```

## Експерименти

| ID | Зміст | Артефакт |
|----|-------|----------|
| **E1** | Точне відтворення оригіналу: n_iter vs eps | `results/E1_repro.csv`, `figures/E1_repro.png` |
| **E2** | 17 стратегій × 3 точності (1e-3, 1e-6, 1e-9) на тесті | `results/E2_*.csv`, `figures/E2_*.png` |
| **E3** | Розподіл оракульних (m\*, k\*) — гістограма + KDE | `figures/E3_*.png` |
| **E4** | Теплові карти n_iter(m, k) — легкий/середній/складний | `figures/E4_heatmaps.png` |
| **E5** | Криві збіжності для 5 інстансів × 17 стратегій | `figures/E5_curves.png` |
| **E6** | OOD-генералізація (50 OOD-інстансів) | `figures/E6_ood.png` |
| **E7** | Чутливість BayesOpt до бюджету викликів | `figures/E7_budget.png` |
| **E8** | Масштабованість за розміром $d \in \{3,5,8\}$ | `results/E8_*.csv`, `figures/E8_scaling.png` |
| **E9** | Вплив $k$ за нульового та ненульового старту | `results/E9_k_init.csv`, `figures/E9_k_init.png` |
| **E10** | Спектральний радіус переходу vs $m$ | `results/E10_*.csv`, `figures/E10_spectral_radius.png` |
| **E11** | Trade-off виграш/час пошуку | `results/E11_time_tradeoff.csv`, `figures/E11_*.png` |
| **E12** | 1D-пошук ($m$) vs 2D-пошук ($m,k$) за різного старту | `results/E12_*.csv`, `figures/E12_mk_nonzero.png` |
| **E13** | Інваріантність до масштабу коефіцієнтів | `results/E13_corpus_scale.csv`, `figures/E13_corpus_scale.png` |

## Ключові метрики

- **Середня кількість ітерацій** на однакових цільових точностях.
- **Частка успіхів** (converged) — розбіжність штрафується.
- **Кількість викликів солвера** (особливо для BayesOpt — для чесного порівняння).
- **OOD-просідання** = (середнє_iter_OOD − середнє_iter_ID) / середнє_iter_ID.

## Фінальні висновки

- `BayesOpt` дає найкращий практичний результат серед стратегій: при $\varepsilon=10^{-6}$ близько 10% економії ітерацій проти `Original`, але ціною ~25 пробних викликів солвера.
- `RandomSearch` є дешевшою онлайн-альтернативою: менший виграш ітерацій, але суттєво нижчий час вибору параметрів.
- `SurrogateMLP`, `kNN`, `EnsembleClassif` і `RL_SAC` не перевершують прості константні/середні baselines; це узгоджується зі слабким зв'язком статичних ознак з оптимальним $m^\star$.
- Параметр `k` інертний при канонічному старті `X0=0`, але стає корисним за ненульового та теплого старту.

## Ліцензія / цитування

Якщо використовуєте код, посилайтеся на оригінальні роботи В. Недашковського
з МГЛД (2015, 2019).
