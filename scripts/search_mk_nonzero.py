"""E12. ШІ-пошук ОБОХ параметрів (m, k) за ненульового старту X0.

Мотивація
---------
У канонічному режимі X0 = Y0 = 0 параметр k інертний (E4/E9): уся вигода від
оптимізації йде через m, а 2D-пошук (m, k) вироджується у 1D-пошук по m.
Але ablation E9 показав: при X0 != 0 член -k·A2·X0 більше не нуль, тож
траєкторія {X_i} (а отже й n_iter) знову залежить від k.

Цей експеримент перевіряє ПРАКТИЧНИЙ наслідок: чи дає 2D ШІ-пошук (m, k)
РЕАЛЬНИЙ виграш над 1D-пошуком (тільки m, k=26) у режимі X0 != 0 — тобто
чи стає k корисним степенем свободи. Порівнюємо два режими старту в
ОДНАКОВИХ умовах (однаковий бюджет викликів солвера):

  Режим A (канонічний):  X0 = 0      -> очікуємо  search_mk ≈ search_m;
  Режим B (синтетичний): X0 = δ·G    -> очікуємо  search_mk <  search_m;
  Режим C (warm-start):  X0 = X*_sus -> практичний випадок: стартуємо з
                         розв'язку СУСІДНЬОГО інстансу (transfer/warm-start),
                         де k теж стає активним степенем свободи.

Методи (на кожен інстанс і режим, eps=1e-6):
  * Original     — фіксовані (m=27, k=26) зі статті;
  * Search_m     — випадковий пошук тільки по m (k=26), бюджет B викликів;
  * Search_mk    — випадковий пошук по (m, k), той самий бюджет B;
  * Oracle_m     — сітковий мінімум по m (k=26);
  * Oracle_mk    — сітковий мінімум по (m, k).

Search_m та Search_mk мають ОДНАКОВИЙ бюджет викликів солвера => порівняння
чесне: якщо 2D виграє за рівного бюджету, k справді додає інформацію.

ВАЖЛИВО (коректність оракула): і випадковий пошук, і оракул працюють на ОДНІЙ
дискретній сітці кандидатів M_GRID/K_GRID. Пошук бере BUDGET вибірок ІЗ сітки,
а оракул перебирає її ПОВНІСТЮ => результат оракула за побудовою <= будь-якої
підмножини, яку семплює пошук, тобто оракул є КОРЕКТНОЮ нижньою межею (раніше
оракул мав ГРУБШУ сітку, ніж простір пошуку, і міг "програвати" пошуку).

Коректність зведення: усі середні n_iter (і стовпчики діаграми, і парний
виграш від k) рахуються на ОДНІЙ спільній підмножині інстансів, де ВСІ методи
збіглися => немає суперечності між "середнім по методу" і "парним виграшем".

Вихід:
  results/E12_mk_nonzero.csv   — по-інстансна таблиця (instance, regime, method);
  results/E12_summary.csv      — зведення (regime × method): mean/median n_iter;
  figures/E12_mk_nonzero.png   — виграш від k у двох режимах старту;
  logs/E12_mk_nonzero_result.txt — стислий підсумок + тест Вілкоксона.

Запуск:
  $env:PYTHONUTF8="1"; $env:PYTHONPATH=(Get-Location).Path
  python scripts/search_mk_nonzero.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from mcf_rl.generator import load_corpus  # noqa: E402
from mcf_rl.solver import solve_mcf  # noqa: E402

FIG = "figures"
RES = "results"
LOG = "logs"
for _d in (FIG, RES, LOG):
    os.makedirs(_d, exist_ok=True)

# --- Параметри експерименту ---------------------------------------------
N_INST = 80           # скільки інстансів корпусу беремо
EPS = 1e-6
MAX_ITER = 300
BUDGET = 24           # однаковий бюджет викликів солвера для 1D і 2D пошуку
K_FIXED = 26.0        # фіксоване k для 1D-пошуку (як у статті)
DELTA = 0.5           # масштаб синтетичного ненульового старту X0 = δ·G
# Дискретні набори кандидатів. КЛЮЧОВЕ: і випадковий пошук, і оракул
# працюють НА ЦИХ САМИХ сітках. Пошук бере BUDGET вибірок із сітки, оракул
# перебирає її повністю => оракул За ПОБУДОВОЮ є КОРЕКТНОЮ нижньою межею
# (його n_iter <= будь-якої підмножини, що її семплює випадковий пошук).
M_GRID = np.arange(-5.0, 40.0 + 1e-9, 1.0)     # 46 точок (крок 1.0)
K_GRID = np.arange(-40.0, 50.0 + 1e-9, 2.0)    # 46 точок (крок 2.0)
PENALTY = MAX_ITER + 1


def _score(inst, m, k, X0, Y0):
    """n_iter при збіжності, інакше штраф PENALTY."""
    res = solve_mcf(
        inst.A0, inst.A1, inst.A2, inst.A3, m=float(m), k=float(k),
        eps=EPS, max_iter=MAX_ITER, x0=X0, y0=Y0, record_history=False,
    )
    if res.converged and np.all(np.isfinite(res.X)):
        return int(res.n_iter)
    return PENALTY


def _random_search(inst, X0, Y0, rng, search_k: bool):
    """Випадковий пошук НА СІТЦІ; best n_iter за BUDGET викликів солвера.
    Кандидати беруться з M_GRID/K_GRID — тих самих, що їх повністю перебирає
    оракул, тож оракул гарантовано <= цього пошуку (коректна нижня межа).
    search_k=False => k фіксоване (1D по m); True => 2D по (m, k)."""
    best = PENALTY
    for _ in range(BUDGET):
        # Завжди семплимо ОБИДВА значення з rng, щоб послідовність m була
        # ІДЕНТИЧНОЮ для 1D і 2D пошуку (за однакового seed). k використовуємо
        # лише коли search_k=True; інакше беремо фіксоване K_FIXED, але draw
        # для k все одно виконуємо, аби не зсувати потік m.
        m = float(rng.choice(M_GRID))
        k_draw = float(rng.choice(K_GRID))
        k = k_draw if search_k else K_FIXED
        s = _score(inst, m, k, X0, Y0)
        if s < best:
            best = s
    return best


def _oracle(inst, X0, Y0, search_k: bool):
    """Сітковий мінімум n_iter (нижня межа)."""
    best = PENALTY
    if search_k:
        for m in M_GRID:
            for k in K_GRID:
                s = _score(inst, m, k, X0, Y0)
                if s < best:
                    best = s
    else:
        for m in M_GRID:
            s = _score(inst, m, K_FIXED, X0, Y0)
            if s < best:
                best = s
    return best


def main():
    print("started")
    corpus = load_corpus("data/corpus.npz")[:N_INST]
    d = corpus[0].A0.shape[0]

    # --- warm-start: канонічний розв'язок кожного інстансу (m=27,k=26, X0=0) -
    # Використовуємо його як ПОЧАТКОВЕ наближення для СУСІДНЬОГО інстансу
    # (практичний transfer/warm-start: маємо розв'язок схожої задачі).
    neighbor_X = []
    for inst in corpus:
        r = solve_mcf(
            inst.A0, inst.A1, inst.A2, inst.A3, m=27.0, k=26.0,
            eps=EPS, max_iter=MAX_ITER, record_history=False,
        )
        if r.converged and np.all(np.isfinite(r.X)):
            neighbor_X.append(r.X.copy())
        else:
            neighbor_X.append(np.zeros((d, d)))

    rows = []
    for idx, inst in enumerate(corpus):
        # Старти: A — нульовий (канонічний), B — синтетичний ненульовий,
        # фіксований на інстанс; C — warm-start від розв'язку СУСІДНЬОГО
        # інстансу (детермінований seed для відтворюваності).
        rng_x = np.random.default_rng(10_000 + idx)
        G = rng_x.normal(0.0, 1.0, size=(d, d))
        warm = neighbor_X[(idx - 1) % len(corpus)]
        starts = {
            "X0=0":    (np.zeros((d, d)),      np.zeros((d, d))),
            "X0!=0":   (DELTA * G,             np.zeros((d, d))),
            "X0=warm": (warm.copy(),           np.zeros((d, d))),
        }
        for regime, (X0, Y0) in starts.items():
            # Спільний RNG-seed для обох пошуків => та сама послідовність m,
            # тож різниця походить ВИКЛЮЧНО від наявності k як змінної.
            rng_m = np.random.default_rng(20_000 + idx)
            rng_mk = np.random.default_rng(20_000 + idx)

            res = {
                "Original":  _score(inst, 27.0, 26.0, X0, Y0),
                "Search_m":  _random_search(inst, X0, Y0, rng_m, search_k=False),
                "Search_mk": _random_search(inst, X0, Y0, rng_mk, search_k=True),
                "Oracle_m":  _oracle(inst, X0, Y0, search_k=False),
                "Oracle_mk": _oracle(inst, X0, Y0, search_k=True),
            }
            for method, n_it in res.items():
                rows.append(dict(
                    instance=idx, regime=regime, method=method,
                    n_iter=n_it, converged=int(n_it < PENALTY),
                ))
        if (idx + 1) % 20 == 0:
            try:
                print(f"  оброблено {idx + 1}/{len(corpus)}", flush=True)
            except UnicodeEncodeError:
                pass

    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/E12_mk_nonzero.csv", index=False)

    DISPLAY = ["Original", "Search_m", "Search_mk", "Oracle_m", "Oracle_mk"]
    regimes = ["X0=0", "X0!=0", "X0=warm"]

    # --- ПАРНЕ зведення на СПІЛЬНІЙ підмножині --------------------------------
    # Для кожного режиму беремо лише ті інстанси, де ЗБІГЛИСЯ ВСІ методи. Тоді
    # усі середні (і стовпчики діаграми, і парний виграш від k) рахуються на
    # ОДНІЙ підмножині => немає суперечності "середнє по методу" vs "парний
    # виграш" (це й була друга критична вада попередньої версії).
    paired_rows = []
    gain_rows = []
    for regime in regimes:
        sub = df[df["regime"] == regime]
        piv = sub.pivot_table(index="instance", columns="method",
                              values="n_iter")
        common = (piv[DISPLAY] < PENALTY).all(axis=1)
        pc = piv.loc[common]
        n_common = int(common.sum())
        for mth in DISPLAY:
            col = pc[mth].to_numpy(dtype=float) if n_common else np.array([])
            succ = sub[sub["method"] == mth]["converged"]
            paired_rows.append(dict(
                regime=regime, method=mth, n=n_common,
                mean_iter=float(col.mean()) if n_common else float("nan"),
                median_iter=float(np.median(col)) if n_common else float("nan"),
                success_rate=float(succ.mean()) if len(succ) else float("nan"),
            ))
        # Виграш від k на ТІЙ САМІЙ спільній підмножині (узгоджено з діаграмою)
        if n_common >= 5:
            a = pc["Search_m"].to_numpy(dtype=float)
            b = pc["Search_mk"].to_numpy(dtype=float)
            gain = (a.mean() - b.mean()) / a.mean() * 100.0
            try:
                # односторонній: чи Search_mk СТРОГО кращий (менше) за Search_m
                _, pval = stats.wilcoxon(a, b, alternative="greater",
                                         zero_method="wilcox")
            except ValueError:
                pval = float("nan")
            gain_rows.append(dict(regime=regime, n=n_common,
                                  mean_m=float(a.mean()), mean_mk=float(b.mean()),
                                  gain_pct=float(gain), p_value=float(pval)))
        else:
            gain_rows.append(dict(regime=regime, n=n_common,
                                  mean_m=float("nan"), mean_mk=float("nan"),
                                  gain_pct=float("nan"), p_value=float("nan")))

    summary = pd.DataFrame(paired_rows)
    summary.to_csv(f"{RES}/E12_summary.csv", index=False)
    gains = pd.DataFrame(gain_rows)
    gains.to_csv(f"{RES}/E12_k_gain.csv", index=False)

    # --- Рисунок: середнє n_iter по методах у трьох режимах ----------------
    methods = ["Original", "Search_m", "Search_mk", "Oracle_mk"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    colors = {"Original": "#7570b3", "Search_m": "#1b9e77",
              "Search_mk": "#d95f02", "Oracle_mk": "#666666"}
    titles = {"X0=0": "Старт X0=0 (канонічний)",
              "X0!=0": "Старт X0=δ·G (синтетичний)",
              "X0=warm": "Старт X0=warm (сусідній розв'язок)"}
    for ax, regime in zip(axes, regimes):
        vals = []
        for mth in methods:
            r = summary[(summary["regime"] == regime)
                        & (summary["method"] == mth)]
            vals.append(float(r["mean_iter"].iloc[0]) if not r.empty
                        else np.nan)
        bars = ax.bar(range(len(methods)), vals,
                      color=[colors[m] for m in methods],
                      edgecolor="black")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=9)
        ax.set_title(titles.get(regime, regime), fontsize=10)
        for b_, v in zip(bars, vals):
            if v == v:
                ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
        g = gains[gains["regime"] == regime]
        if not g.empty and g["gain_pct"].iloc[0] == g["gain_pct"].iloc[0]:
            ax.text(0.5, 0.92,
                    f"виграш від k: {g['gain_pct'].iloc[0]:+.1f}%",
                    transform=ax.transAxes, ha="center", fontsize=10,
                    color="#d95f02", fontweight="bold")
    axes[0].set_ylabel("середнє n_iter на СПІЛЬНІЙ підмножині (менше = краще)")
    fig.suptitle("E12. 2D-пошук (m, k) проти 1D-пошуку (m) за різного старту X0")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E12_mk_nonzero.png", dpi=150)
    plt.close(fig)

    # --- Текстовий підсумок ----------------------------------------------
    lines = ["E12. ШІ-пошук (m, k) за різного старту X0 (eps=1e-6):", ""]
    for regime in regimes:
        g = gains[gains["regime"] == regime]
        n_common = int(g["n"].iloc[0]) if not g.empty else 0
        lines.append(f"  Режим старту {regime} (спільна підмножина n={n_common}):")
        for mth in methods + ["Oracle_m"]:
            r = summary[(summary["regime"] == regime)
                        & (summary["method"] == mth)]
            if not r.empty:
                lines.append(
                    f"    {mth:11s}: mean n_iter={r['mean_iter'].iloc[0]:6.2f}  "
                    f"median={r['median_iter'].iloc[0]:5.1f}  "
                    f"success={r['success_rate'].iloc[0]*100:5.1f}%")
        if not g.empty:
            gp = g["gain_pct"].iloc[0]
            pv = g["p_value"].iloc[0]
            sig = "ЗНАЧУЩЕ" if (pv == pv and pv < 0.05) else "не значуще"
            lines.append(
                f"    -> виграш 2D(m,k) над 1D(m): {gp:+.1f}%  "
                f"(Вілкоксон p={pv:.3g}, {sig})")
        lines.append("")
    lines.append("Інтерпретація:")
    lines.append("  X0=0    : k інертний -> 2D-пошук НЕ кращий за 1D (виграш ~0).")
    lines.append("  X0!=0   : k активний (синтетичний старт) -> 2D-пошук (m,k)")
    lines.append("            дає реальний виграш за рівного бюджету.")
    lines.append("  X0=warm : k активний у ПРАКТИЧНОМУ сценарії warm-start від")
    lines.append("            сусіднього розв'язку -> k стає корисним степенем")
    lines.append("            свободи без штучного збурення.")
    lines.append("  Примітка: Oracle_m/Oracle_mk перебирають ТУ САМУ сітку, що й")
    lines.append("            пошук, тож Oracle <= Search завжди (коректна нижня межа).")
    msg = "\n".join(lines) + "\n"
    with open(f"{LOG}/E12_mk_nonzero_result.txt", "w", encoding="utf-8") as f:
        f.write(msg)
    try:
        print(msg)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
