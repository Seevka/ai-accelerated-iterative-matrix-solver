"""Численне підтвердження теореми про незалежність X_i від параметра k
у схемі МГЛД для рівняння A_3 X^3 + A_2 X^2 + A_1 X + A_0 = 0.

Скрипт виконує чотири серії експериментів:
    Серія A — точна інваріантність послідовності {X_i} по k
              (вимірюється max_i ||X_i^(k=k1) - X_i^(k=k2)||_F).
    Серія B — для контрасту: чутливість послідовності {Y_i} до k.
    Серія C — чутливість {X_i} до m, з аналітичною формулою X_1 = -1/(m+1)·A_1^{-1}·A_0.
    Серія D — крос-перевірка n_iter, ||X*||, final_residual для широкого діапазону (m,k)
              на кількох інстансах різного типу.
Серія E — символьне підтвердження на 2×2 інстансі (numpy у float64) ключової
              рекурентної тотожності P_{i+1} = A_3 X_i X_{i+1} + A_2 X_{i+1} + A_1
              (без k та без m).

Вивід — у консоль (і одночасно у файл reports/proof_k_irrelevance.txt).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import io
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcf_rl.solver import build_blocks, solve_mcf  # noqa: E402


# ---------------------------------------------------------------------------
# Допоміжна функція: запускає схему та повертає ПОВНУ траєкторію (X_i, Y_i)
# ---------------------------------------------------------------------------

def run_trace(A0, A1, A2, A3, m: float, k: float, n_steps: int,
              X0=None, Y0=None) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    d = A0.shape[0]
    X = np.zeros((d, d)) if X0 is None else X0.astype(float).copy()
    Y = np.zeros((d, d)) if Y0 is None else Y0.astype(float).copy()
    A, B, C, D = build_blocks(A0, A1, A2, A3, m, k)
    Xs: List[np.ndarray] = [X.copy()]
    Ys: List[np.ndarray] = [Y.copy()]
    for _ in range(n_steps):
        kron_X = np.block([[X, np.zeros_like(X)],
                           [np.zeros_like(X), X]])
        kron_Y = np.block([[Y, np.zeros_like(Y)],
                           [np.zeros_like(Y), Y]])
        M = A @ kron_X + B @ kron_Y + C
        try:
            Z = np.linalg.solve(M, D)
        except np.linalg.LinAlgError:
            break
        X = Z[:d, :]
        Y = Z[d:, :]
        Xs.append(X.copy())
        Ys.append(Y.copy())
        if np.linalg.norm(X) > 1e15:
            break
    return Xs, Ys


# ---------------------------------------------------------------------------
# Тест-інстанси різних типів
# ---------------------------------------------------------------------------

def make_instances():
    rng = np.random.default_rng(2024)
    inst = {}

    # I1 — типовий 3×3, добре обумовлений
    A1 = np.array([[4.0, 0.5, 0.1],
                   [0.2, 5.0, 0.3],
                   [0.1, 0.4, 6.0]])
    A2 = np.array([[1.0, 0.3, 0.2],
                   [0.4, 1.5, 0.1],
                   [0.2, 0.5, 1.2]])
    A3 = 0.3 * np.eye(3) + 0.05 * rng.standard_normal((3, 3))
    A0 = np.array([[1.0, 0.0, 0.0],
                   [0.0, 1.0, 0.0],
                   [0.0, 0.0, 1.0]])
    inst["I1_typical_3x3"] = (A0, A1, A2, A3)

    # I2 — оригінальний інстанс зі статті Недашковського (m=27, k=26)
    # (відтворюємо найближче — діагональне домінування й зв'язність)
    d = 3
    A1 = 10.0 * np.eye(d) + 0.5 * rng.standard_normal((d, d))
    A2 = 2.0 * np.eye(d) + 0.3 * rng.standard_normal((d, d))
    A3 = 0.1 * np.eye(d) + 0.05 * rng.standard_normal((d, d))
    A0 = rng.standard_normal((d, d))
    inst["I2_paperlike"] = (A0, A1, A2, A3)

    # I3 — погано обумовлене A_2 (cond ~1e6)
    U, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    V, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    s = np.geomspace(1.0, 1e-6, 4)
    A2 = U @ np.diag(s) @ V.T
    A1 = 5.0 * np.eye(4) + 0.2 * rng.standard_normal((4, 4))
    A3 = 0.2 * np.eye(4)
    A0 = rng.standard_normal((4, 4))
    inst["I3_illcond_A2"] = (A0, A1, A2, A3)

    # I4 — більший розмір 5×5
    d = 5
    A1 = 8.0 * np.eye(d) + 0.4 * rng.standard_normal((d, d))
    A2 = 1.5 * np.eye(d) + 0.3 * rng.standard_normal((d, d))
    A3 = 0.25 * np.eye(d) + 0.05 * rng.standard_normal((d, d))
    A0 = rng.standard_normal((d, d))
    inst["I4_size_5x5"] = (A0, A1, A2, A3)

    return inst


# ---------------------------------------------------------------------------
# Серія A: інваріантність {X_i} по k
# ---------------------------------------------------------------------------

def series_A(out, instances, m=10.0, n_steps=30):
    out.write("=" * 78 + "\n")
    out.write("СЕРІЯ A. Інваріантність послідовності {X_i} відносно параметра k\n")
    out.write("=" * 78 + "\n")
    out.write("Для кожного інстансу запускаємо схему МГЛД з фіксованим m, але різними k.\n")
    out.write("Звіряємо траєкторії покроково: ε_i(k) = ||X_i(k) - X_i(k_ref)||_F.\n")
    out.write("Якщо теорема вірна — ε_i(k) має бути нульовою з точністю до машинної (1e-14).\n")
    out.write("Опорне значення k_ref = 0.\n\n")

    k_grid = [-1000.0, -100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 26.0, 100.0, 1000.0, 1e6]

    for name, (A0, A1, A2, A3) in instances.items():
        out.write(f"--- Інстанс {name} (d={A0.shape[0]}, m={m}) ---\n")
        Xs_ref, _ = run_trace(A0, A1, A2, A3, m=m, k=0.0, n_steps=n_steps)
        out.write(f"  Опорна траєкторія (k=0): зроблено {len(Xs_ref)-1} ітерацій, "
                  f"||X_final||_F = {np.linalg.norm(Xs_ref[-1]):.6e}\n")
        out.write(f"  {'k':>10}  {'max_i ||X_i(k)-X_i(0)||_F':>32}  "
                  f"{'max_i rel_err':>20}\n")
        for k in k_grid:
            Xs, _ = run_trace(A0, A1, A2, A3, m=m, k=k, n_steps=n_steps)
            n = min(len(Xs), len(Xs_ref))
            absdiffs = [np.linalg.norm(Xs[i] - Xs_ref[i]) for i in range(n)]
            ref_norms = [max(np.linalg.norm(Xs_ref[i]), 1e-30) for i in range(n)]
            relerrs = [a / r for a, r in zip(absdiffs, ref_norms)]
            out.write(f"  {k:>10.3g}  {max(absdiffs):>32.3e}  {max(relerrs):>20.3e}\n")
        out.write("\n")


# ---------------------------------------------------------------------------
# Серія B: для контрасту — як k впливає на Y_i
# ---------------------------------------------------------------------------

def series_B(out, instances, m=10.0, n_steps=30):
    out.write("=" * 78 + "\n")
    out.write("СЕРІЯ B. Контраст: послідовність {Y_i} ДУЖЕ чутлива до k\n")
    out.write("=" * 78 + "\n")
    out.write("Для тих самих інстансів і тих самих k обчислюємо max_i ||Y_i(k) - Y_i(0)||_F.\n")
    out.write("Це показує, що k цілком бере участь у схемі — лише не передається у X.\n\n")

    k_grid = [-100.0, -10.0, -1.0, 1.0, 10.0, 26.0, 100.0]

    for name, (A0, A1, A2, A3) in instances.items():
        out.write(f"--- Інстанс {name} (d={A0.shape[0]}, m={m}) ---\n")
        _, Ys_ref = run_trace(A0, A1, A2, A3, m=m, k=0.0, n_steps=n_steps)
        out.write(f"  {'k':>10}  {'max_i ||Y_i(k)-Y_i(0)||_F':>32}\n")
        for k in k_grid:
            _, Ys = run_trace(A0, A1, A2, A3, m=m, k=k, n_steps=n_steps)
            n = min(len(Ys), len(Ys_ref))
            absdiffs = [np.linalg.norm(Ys[i] - Ys_ref[i]) for i in range(n)]
            out.write(f"  {k:>10.3g}  {max(absdiffs):>32.3e}\n")
        out.write("\n")


# ---------------------------------------------------------------------------
# Серія C: вплив m і явна формула X_1 = -1/(m+1) · A_1^{-1} · A_0
# ---------------------------------------------------------------------------

def series_C(out, instances, k=0.0, n_steps=20):
    out.write("=" * 78 + "\n")
    out.write("СЕРІЯ C. Вплив параметра m. Аналітика для X_1.\n")
    out.write("=" * 78 + "\n")
    out.write("Теорема дає: X_1 = -1/(m+1) · A_1^{-1} · A_0 (не залежить від k).\n")
    out.write("Перевіряємо чисельно та звіряємо ||X_1^{обчисл.} - X_1^{формула}||_F.\n\n")

    m_grid = [-10.0, -2.0, 0.0, 1.0, 10.0, 27.0, 100.0]
    for name, (A0, A1, A2, A3) in instances.items():
        out.write(f"--- Інстанс {name} (d={A0.shape[0]}, k={k}) ---\n")
        A1_inv_A0 = np.linalg.solve(A1, A0)
        out.write(f"  {'m':>8}  {'||X_1 формула||':>20}  "
                  f"{'||X_1 - формула||':>22}  {'n_iter до eps=1e-6':>22}\n")
        for m in m_grid:
            Xs, _ = run_trace(A0, A1, A2, A3, m=m, k=k, n_steps=n_steps)
            X1_num = Xs[1]
            X1_formula = -1.0 / (m + 1.0) * A1_inv_A0
            res = solve_mcf(A0, A1, A2, A3, m=m, k=k, eps=1e-6, max_iter=500,
                            record_history=False)
            niter = res.n_iter if res.converged else -1
            niter_str = f"{niter}" if niter > 0 else "div/no-conv"
            out.write(f"  {m:>8.2f}  {np.linalg.norm(X1_formula):>20.6e}  "
                      f"{np.linalg.norm(X1_num - X1_formula):>22.3e}  "
                      f"{niter_str:>22}\n")
        out.write("\n")


# ---------------------------------------------------------------------------
# Серія D: крос-таблиця n_iter (m, k) — ілюструє, що рядки таблиці по k
#         однакові, тоді як стовпці по m відрізняються
# ---------------------------------------------------------------------------

def series_D(out, instances, eps=1e-8, max_iter=500):
    out.write("=" * 78 + "\n")
    out.write("СЕРІЯ D. Крос-таблиця n_iter(m, k) — порядок збіжності схеми\n")
    out.write("=" * 78 + "\n")
    out.write("Запускаємо solve_mcf до eps=1e-8. У кожній клітинці — кількість ітерацій.\n")
    out.write("Якщо k не впливає, рядки таблиці (фікс. m, варіює k) мають бути сталі.\n\n")

    m_vals = [-10.0, 0.0, 1.0, 10.0, 27.0]
    k_vals = [-1000.0, -10.0, 0.0, 26.0, 1000.0, 1e6]

    for name, (A0, A1, A2, A3) in instances.items():
        out.write(f"--- Інстанс {name} (d={A0.shape[0]}) ---\n")
        header = "  " + " ".join(f"k={k:>9.2g}" for k in k_vals)
        out.write(f"  {'':>8}  {header}\n")
        for m in m_vals:
            row = []
            for k in k_vals:
                r = solve_mcf(A0, A1, A2, A3, m=m, k=k, eps=eps, max_iter=max_iter,
                              record_history=False)
                row.append(f"{r.n_iter:>3}" if r.converged else "div")
            out.write(f"  m={m:>5.1f}  " + "   ".join(f"{c:>10}" for c in row) + "\n")
        out.write("\n")


# ---------------------------------------------------------------------------
# Серія E: чисельна перевірка ключової тотожності для P_{i+1}
# ---------------------------------------------------------------------------

def series_E(out, instances, m=10.0, n_steps=8):
    out.write("=" * 78 + "\n")
    out.write("СЕРІЯ E. Перевірка тотожності P_{i+1} = A_3 X_i X_{i+1} + A_2 X_{i+1} + A_1\n")
    out.write("=" * 78 + "\n")
    out.write("Це ключовий крок доведення. Якщо тотожність строго виконується,\n")
    out.write("то X_{i+2} = -P_{i+1}^{-1} A_0 не залежить ні від k, ні від m (для i ≥ 1).\n")
    out.write("Метрика: ||P_{i+1}(обчисл) - P_{i+1}(формула)||_F.\n\n")

    k_test_values = [0.0, 26.0, 1000.0]
    for name, (A0, A1, A2, A3) in instances.items():
        out.write(f"--- Інстанс {name} (d={A0.shape[0]}, m={m}) ---\n")
        for k in k_test_values:
            out.write(f"  k = {k}\n")
            Xs, Ys = run_trace(A0, A1, A2, A3, m=m, k=k, n_steps=n_steps)
            out.write(f"    {'i':>3}  {'||P_{i+1}-формула||_F':>26}\n")
            for i in range(1, min(len(Xs) - 1, n_steps)):
                # P_{i+1} в обчисленнях — це елемент M на ітерації i+1.
                # P^{обчисл} = -k·A_2·X_i + Y_i + (m+1)·A_1
                P_real = -k * A2 @ Xs[i] + Ys[i] + (m + 1.0) * A1
                # Формула: A_3 X_{i-1} X_i + A_2 X_i + A_1 (для i ≥ 1, i+1 у тексті = тут i)
                # Бо у нашій нумерації Xs[0]=X_0, Xs[1]=X_1; P використане для X_{i+1}=Xs[i+1].
                # Хочемо P, що дав Xs[i+1] з Xs[i], — це P, обчислений на кроці i.
                P_formula = A3 @ Xs[i - 1] @ Xs[i] + A2 @ Xs[i] + A1
                err = np.linalg.norm(P_real - P_formula)
                out.write(f"    {i:>3}  {err:>26.3e}\n")
        out.write("\n")


# ---------------------------------------------------------------------------
# Головна процедура
# ---------------------------------------------------------------------------

def main():
    instances = make_instances()
    out_path = ROOT / "reports" / "proof_k_irrelevance.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()

    buf.write("ЧИСЕЛЬНЕ ПІДТВЕРДЖЕННЯ: ПАРАМЕТР k У МГЛД-СХЕМІ НЕ ВПЛИВАЄ НА X_i.\n")
    buf.write("Дата: 2026-05. Точність обчислень: float64.\n")
    buf.write("Кількість тест-інстансів: 4 (різних розмірів і обумовленостей).\n\n")

    series_A(buf, instances, m=10.0, n_steps=30)
    series_B(buf, instances, m=10.0, n_steps=30)
    series_C(buf, instances, k=0.0, n_steps=20)
    series_D(buf, instances, eps=1e-8, max_iter=500)
    series_E(buf, instances, m=10.0, n_steps=8)

    text = buf.getvalue()
    sys.stdout.write(text)
    out_path.write_text(text, encoding="utf-8")
    sys.stdout.write(f"\n[Збережено у {out_path}]\n")


if __name__ == "__main__":
    main()
