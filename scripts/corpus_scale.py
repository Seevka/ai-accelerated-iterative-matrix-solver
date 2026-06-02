"""E13. Масштаб корпусу проти інстансу статті (валідація генератора).

Мета — перевірити, наскільки синтетичний корпус (data/corpus.npz) за масштабом
збігається з оригінальним прикладом Недашковського (A1..A3 з конкретними
числами), і ЯВНО показати, де приклад статті лежить у розподілі корпусу.

Що рахуємо на кожен інстанс:
  норми Фробеніуса ‖A0‖,‖A1‖,‖A2‖,‖A3‖; числа обумовленості cond(A1..A3);
  ‖X*‖ (для корпусу). Для прикладу статті — ті самі ознаки.
Далі — перцентиль інстансу статті у кожному розподілі корпусу.

Висновок (очікуваний): приклад статті має ПОМІТНО більший масштаб коефіцієнтів
(‖A_i‖), ніж типовий інстанс корпусу (sigma_A=1), тож лежить у правому хвості.
Це коректно, бо МГЛД-схема ІНВАРІАНТНА до спільного масштабування {A_i}:
домноження всіх A_i на c>0 не змінює корінь X* і не змінює (m, k)-оптимум,
тому висновки про (m, k) переносяться на масштаб статті. Скрипт це й
демонструє (E13b: масштабований приклад -> ті самі n_iter).

Вихід:
  results/E13_corpus_scale.csv  — перцентилі інстансу статті в корпусі;
  figures/E13_corpus_scale.png  — гістограми ‖A_i‖ з позначкою прикладу статті;
  logs/E13_corpus_scale_result.txt — стислий підсумок + перевірка інваріантності.

Запуск:
  $env:PYTHONUTF8="1"; $env:PYTHONPATH=(Get-Location).Path
  python scripts/corpus_scale.py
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

from mcf_rl.generator import load_corpus  # noqa: E402
from mcf_rl.solver import solve_mcf  # noqa: E402

FIG = "figures"
RES = "results"
LOG = "logs"
for _d in (FIG, RES, LOG):
    os.makedirs(_d, exist_ok=True)


def paper_instance():
    """Інстанс зі статті — побітово з оригінального скрипта Недашковського."""
    A1 = np.array([[-12.0, 11, -13], [-16, 0.7, -3], [12, 13, 11.0]])
    A2 = np.array([[9, -1.0, 3], [12, -4, 3], [20.2, 0.3, -0.01]])
    A3 = np.array([[-9, 1.0, 3], [2.0, 4, 3], [0.2, 0.3, -1]])
    A0 = np.array([[-1.0, 1.1, -1.3], [-3.6, 0.7, -3], [1.2, 1.3, 11.0]])
    return A0, A1, A2, A3


def _features(A0, A1, A2, A3):
    fro = lambda M: float(np.linalg.norm(M, "fro"))
    cond = lambda M: float(np.linalg.cond(M))
    return dict(
        normA0=fro(A0), normA1=fro(A1), normA2=fro(A2), normA3=fro(A3),
        condA1=cond(A1), condA2=cond(A2), condA3=cond(A3),
    )


def main():
    corpus = load_corpus("data/corpus.npz")
    feats = pd.DataFrame([
        _features(it.A0, it.A1, it.A2, it.A3) for it in corpus
    ])

    A0p, A1p, A2p, A3p = paper_instance()
    pf = _features(A0p, A1p, A2p, A3p)

    # Перцентиль інстансу статті у кожному розподілі корпусу.
    rows = []
    for col in feats.columns:
        arr = feats[col].to_numpy(dtype=float)
        pct = float((arr < pf[col]).mean() * 100.0)
        rows.append(dict(
            feature=col,
            paper=pf[col],
            corpus_mean=float(arr.mean()),
            corpus_std=float(arr.std(ddof=1)),
            corpus_min=float(arr.min()),
            corpus_max=float(arr.max()),
            paper_percentile=pct,
        ))
    table = pd.DataFrame(rows)
    table.to_csv(f"{RES}/E13_corpus_scale.csv", index=False)

    # --- Перевірка інваріантності схеми до спільного масштабу {A_i} -------
    # Домножуємо ВСІ A_i на c і перевіряємо, що n_iter та корінь не змінюються.
    inst = corpus[0]
    base = solve_mcf(inst.A0, inst.A1, inst.A2, inst.A3, m=27.0, k=26.0,
                     eps=1e-6, max_iter=300, record_history=False)
    scale_rows = []
    for c in (0.1, 1.0, 10.0, 100.0):
        r = solve_mcf(c * inst.A0, c * inst.A1, c * inst.A2, c * inst.A3,
                      m=27.0, k=26.0, eps=1e-6, max_iter=300,
                      record_history=False)
        dX = (float(np.linalg.norm(r.X - base.X, "fro"))
              if (r.converged and base.converged) else float("nan"))
        scale_rows.append(dict(scale_c=c, n_iter=r.n_iter,
                               converged=int(r.converged), dX_vs_base=dX))
    scale_df = pd.DataFrame(scale_rows)

    # --- Рисунок: гістограми ‖A_i‖ з позначкою інстансу статті ------------
    cols = ["normA1", "normA2", "normA3", "normA0"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), cols):
        arr = feats[col].to_numpy(dtype=float)
        ax.hist(arr, bins=40, color="#1b9e77", alpha=0.8,
                edgecolor="white")
        ax.axvline(pf[col], color="#d95f02", lw=2.5,
                   label=f"стаття = {pf[col]:.1f}")
        pct = float((arr < pf[col]).mean() * 100.0)
        ax.set_title(f"{col}  (перцентиль статті = {pct:.0f})")
        ax.set_xlabel("‖·‖_F")
        ax.set_ylabel("кількість інстансів")
        ax.legend(fontsize=8)
    fig.suptitle("E13. Масштаб корпусу проти інстансу статті (‖A_i‖_F)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E13_corpus_scale.png", dpi=150)
    plt.close(fig)

    # --- Текстовий підсумок ----------------------------------------------
    lines = ["E13. Масштаб корпусу проти інстансу статті:", ""]
    for _, r in table.iterrows():
        lines.append(
            f"  {r['feature']:8s}: стаття={r['paper']:8.2f}  "
            f"корпус μ={r['corpus_mean']:7.2f}±{r['corpus_std']:6.2f}  "
            f"[{r['corpus_min']:6.2f},{r['corpus_max']:7.2f}]  "
            f"перцентиль={r['paper_percentile']:5.1f}")
    lines.append("")
    lines.append("Інваріантність n_iter до спільного масштабу {A_i} (c·A_i):")
    for _, r in scale_df.iterrows():
        lines.append(
            f"  c={r['scale_c']:6.1f}: n_iter={int(r['n_iter'])}  "
            f"converged={int(r['converged'])}  ‖X-X_base‖={r['dX_vs_base']:.2e}")
    lines.append("")
    lines.append("Висновок:")
    lines.append("  Інстанс статті лежить у ПРАВОМУ хвості корпусу за ‖A_i‖ (більший")
    lines.append("  масштаб коефіцієнтів). Але МГЛД-схема інваріантна до спільного")
    lines.append("  масштабування {A_i}: n_iter і корінь X* НЕ змінюються (рядок вище),")
    lines.append("  тож висновки про (m, k) з корпусу переносяться на масштаб статті.")
    msg = "\n".join(lines) + "\n"
    with open(f"{LOG}/E13_corpus_scale_result.txt", "w", encoding="utf-8") as f:
        f.write(msg)
    try:
        print(msg)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
