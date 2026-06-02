"""E9. Ablation з ненульовою ініціалізацією X0.

Мета — суворо пояснити, ЧОМУ параметр k інертний, і виправдати його
збереження у двопараметричній постановці (m, k).

Теза:
  Інваріантність {X_i} відносно k справджується ЛИШЕ за канонічного старту
  X0 = Y0 = 0. Тоді на першій ітерації член -k·A2·X0 = 0 зникає, а далі
  k скорочується тотожністю -k + (k+1) = 1. Якщо ж X0 != 0, член -k·A2·X0
  вже не нуль і траєкторія {X_i} ПОЧИНАЄ залежати від k.

Експеримент:
  Для набору інстансів і фіксованого m порівнюємо траєкторії {X_i(k)} з
  опорною {X_i(k_ref)} при двох режимах старту:
    (A) X0 = Y0 = 0          -> очікуємо max_i ||ΔX_i|| ~ 1e-15 (k інертний);
    (B) X0 = δ·G, Y0 = 0     -> очікуємо max_i ||ΔX_i|| >> 0 (k активний).

Вихід:
  results/E9_k_init.csv     — таблиця залежності розбіжності від (режим, k);
  figures/E9_k_init.png     — наочна різниця між X0=0 та X0!=0.

Запуск:
  $env:PYTHONUTF8="1"; $env:PYTHONPATH=(Get-Location).Path
  python scripts/ablation_k_init.py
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

from mcf_rl.solver import build_blocks  # noqa: E402

FIG = "figures"
RES = "results"
LOG = "logs"
for _d in (FIG, RES, LOG):
    os.makedirs(_d, exist_ok=True)

# Параметри експерименту
M_FIXED = 10.0
N_ITER = 30
K_VALUES = [-100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 26.0, 100.0]
K_REF = 0.0
DELTA = 0.3  # масштаб ненульового старту X0


# Інстанс зі статті (взято побітово з оригінального скрипта Недашковського)
def paper_instance():
    A1 = np.array([[-12.0, 11, -13], [-16, 0.7, -3], [12, 13, 11.0]])
    A2 = np.array([[9, -1.0, 3], [12, -4, 3], [20.2, 0.3, -0.01]])
    A3 = np.array([[-9, 1.0, 3], [2.0, 4, 3], [0.2, 0.3, -1]])
    A0 = np.array([[-1.0, 1.1, -1.3], [-3.6, 0.7, -3], [1.2, 1.3, 11.0]])
    return A0, A1, A2, A3


def synthetic_instances(n=3, seed=0):
    """Кілька випадкових добре-обумовлених інстансів для перевірки робастності."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        def well(d=3):
            for _ in range(50):
                M = rng.normal(0, 1, (d, d))
                sv = np.linalg.svd(M, compute_uv=False)
                if sv[-1] > 0 and sv[0] / sv[-1] <= 1e3:
                    return M
            return M
        out.append((well(), well(), well(), well()))
    return out


def run_trajectory(A0, A1, A2, A3, m, k, X0, Y0, n_iter):
    """Чистий прогін схеми n_iter кроків; повертає список {X_i}."""
    d = A0.shape[0]
    A, B, C, D = build_blocks(A0, A1, A2, A3, m, k)
    X = X0.copy()
    Y = Y0.copy()
    traj = [X.copy()]
    for _ in range(n_iter):
        kron_X = np.block([[X, np.zeros_like(X)], [np.zeros_like(X), X]])
        kron_Y = np.block([[Y, np.zeros_like(Y)], [np.zeros_like(Y), Y]])
        M = A @ kron_X + B @ kron_Y + C
        try:
            Z = np.linalg.solve(M, D)
        except np.linalg.LinAlgError:
            break
        X = Z[:d, :]
        Y = Z[d:, :]
        if not np.all(np.isfinite(X)):
            break
        traj.append(X.copy())
    return traj


def max_traj_diff(traj_k, traj_ref):
    """max_i ||X_i(k) - X_i(k_ref)||_F по спільній довжині траєкторій."""
    n = min(len(traj_k), len(traj_ref))
    if n == 0:
        return float("nan")
    return max(float(np.linalg.norm(traj_k[i] - traj_ref[i], "fro"))
               for i in range(n))


def ablation_one(A0, A1, A2, A3, label, X0_seed):
    d = A0.shape[0]
    Y0 = np.zeros((d, d))
    rows = []
    for mode, X0 in (("X0=0", np.zeros((d, d))),
                     ("X0!=0", DELTA * X0_seed)):
        ref = run_trajectory(A0, A1, A2, A3, M_FIXED, K_REF, X0, Y0, N_ITER)
        for k in K_VALUES:
            traj = run_trajectory(A0, A1, A2, A3, M_FIXED, k, X0, Y0, N_ITER)
            rows.append(dict(instance=label, mode=mode, k=k,
                             max_dX=max_traj_diff(traj, ref)))
    return rows


def main():
    insts = [("paper", *paper_instance())]
    for i, (a0, a1, a2, a3) in enumerate(synthetic_instances(3, seed=1)):
        insts.append((f"rand{i+1}", a0, a1, a2, a3))

    rng = np.random.default_rng(7)
    all_rows = []
    for label, A0, A1, A2, A3 in insts:
        X0_seed = rng.normal(0, 1, A0.shape)
        all_rows.extend(ablation_one(A0, A1, A2, A3, label, X0_seed))

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{RES}/E9_k_init.csv", index=False)

    # Зведення: максимум розбіжності по k у кожному режимі (на paper-інстансі)
    paper = df[df["instance"] == "paper"]
    z = paper[paper["mode"] == "X0=0"]["max_dX"].max()
    nz = paper[paper["mode"] == "X0!=0"]["max_dX"].max()

    # --- Рисунок ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, color, mk in (("X0=0", "#1b9e77", "o"),
                            ("X0!=0", "#d95f02", "s")):
        sub = paper[paper["mode"] == mode].sort_values("k")
        ax.plot(sub["k"], np.maximum(sub["max_dX"], 1e-18),
                marker=mk, color=color, label=f"старт {mode}")
    ax.set_yscale("log")
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\max_i \|X_i(k)-X_i(k_{ref})\|_F$")
    ax.set_title("E9. Чутливість траєкторії {X_i} до k за різного старту X0\n"
                 f"(інстанс зі статті, m={M_FIXED:g})")
    ax.axhline(1e-12, ls="--", color="gray", lw=1)
    ax.text(0.02, 0.05, "нижче пунктиру — машинний нуль (k інертний)",
            transform=ax.transAxes, fontsize=9, color="gray")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/E9_k_init.png", dpi=150)
    plt.close(fig)

    msg = (
        "E9. Ablation X0:\n"
        f"  paper-інстанс, m={M_FIXED:g}, k у {K_VALUES}\n"
        f"  X0=0   : max_i max_k ||ΔX_i|| = {z:.3e}  (k інертний)\n"
        f"  X0!=0  : max_i max_k ||ΔX_i|| = {nz:.3e}  (k активний)\n"
        f"  підсилення чутливості: {nz / max(z, 1e-30):.2e}x\n"
        f"  -> інваріантність до k існує ЛИШЕ за канонічного старту X0=Y0=0.\n"
    )
    with open(f"{LOG}/E9_k_init_result.txt", "w", encoding="utf-8") as f:
        f.write(msg)
    try:
        print(msg)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
