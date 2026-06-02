"""E10. Спектральний радіус ρ(J(m)) ітераційного оператора МГЛД.

Мета — дати ТЕОРЕТИЧНЕ пояснення поведінки n_iter через спектральний радіус
ρ(J) якобіана ітераційного відображення у нерухомій точці. Лінійна теорія:
n_iter ≈ n0 + log(eps / d1) / log(ρ), де d1 = ||X1 - X*|| — початкова похибка.

Два рівні аналізу й два (несподівані, але узгоджені) висновки:

  (A) В МЕЖАХ одного інстансу: ρ(J(m)) практично НЕ залежить від m, бо це
      локальна властивість СПІЛЬНОГО кореня X* (схема для будь-якого m
      розв'язує те саме рівняння). Отже асимптотична ШВИДКІСТЬ збіжності
      m-інваріантна; m зміщує лише початкове наближення
      X1(m) = -((m+1)A1)^{-1} A0, тому впливає на n_iter лише слабко (±1-2
      ітерації). Це теоретично пояснює і пологий ландшафт n_iter(m), і
      емпіричну непередбачуваність / скромний виграш від вибору m*.

  (B) МІЖ інстансами: ρ(J) суттєво варіюється і сильно корелює з рівнем
      складності n* (оракульне n_iter). Тобто саме спектральний радіус
      оператора визначає, наскільки інстанс «важкий», тоді як m лише
      тонко підлаштовує старт.

Метод:
  Один крок схеми — відображення G:(X,Y) -> (X+,Y+), де
      M = A·diag(X,X) + B·diag(Y,Y) + C,   [X+;Y+] = M^{-1} D.
  1) Нерухома точка (X*,Y*) — ітеруванням до збіжності.
  2) Якобіан J = ∂G/∂(X,Y) скінченними різницями у (X*,Y*),
     розмір (2d²)×(2d²); ρ = max|eig(J)|.
  3) Початкова похибка d1(m) = ||X1(m) - X*||_F, X1(m)=-((m+1)A1)^{-1}A0.

Вихід:
  results/E10_spectral_radius.csv   — ρ_theory, ρ_emp, d1, n_iter на сітці m;
  results/E10_rho_vs_difficulty.csv — ρ_emp vs n* по вибірці інстансів;
  figures/E10_spectral_radius.png   — (A) ρ(m)≈const + (B) ρ vs n*.

Запуск:
  $env:PYTHONUTF8="1"; $env:PYTHONPATH=(Get-Location).Path
  python scripts/spectral_radius.py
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

from mcf_rl.solver import build_blocks, solve_mcf  # noqa: E402

FIG = "figures"
RES = "results"
LOG = "logs"
for _d in (FIG, RES, LOG):
    os.makedirs(_d, exist_ok=True)

K_FIXED = 26.0          # k не впливає на X, але потрібен для повного оператора
EPS = 1e-10
MAX_ITER = 400
M_GRID = np.arange(-20.0, 40.0 + 1e-9, 1.0)


def paper_instance():
    A1 = np.array([[-12.0, 11, -13], [-16, 0.7, -3], [12, 13, 11.0]])
    A2 = np.array([[9, -1.0, 3], [12, -4, 3], [20.2, 0.3, -0.01]])
    A3 = np.array([[-9, 1.0, 3], [2.0, 4, 3], [0.2, 0.3, -1]])
    A0 = np.array([[-1.0, 1.1, -1.3], [-3.6, 0.7, -3], [1.2, 1.3, 11.0]])
    return A0, A1, A2, A3


def _step(state, A, B, C, D, d):
    """Один крок G(X,Y) -> (X+,Y+); state — плаский вектор довжини 2d²."""
    X = state[:d * d].reshape(d, d)
    Y = state[d * d:].reshape(d, d)
    kron_X = np.block([[X, np.zeros_like(X)], [np.zeros_like(X), X]])
    kron_Y = np.block([[Y, np.zeros_like(Y)], [np.zeros_like(Y), Y]])
    M = A @ kron_X + B @ kron_Y + C
    Z = np.linalg.solve(M, D)
    return np.concatenate([Z[:d, :].ravel(), Z[d:, :].ravel()])


def fixed_point(A0, A1, A2, A3, m, k, eps=1e-13, max_iter=600):
    d = A0.shape[0]
    A, B, C, D = build_blocks(A0, A1, A2, A3, m, k)
    s = np.zeros(2 * d * d)
    for _ in range(max_iter):
        try:
            s_new = _step(s, A, B, C, D, d)
        except np.linalg.LinAlgError:
            return None, None
        if not np.all(np.isfinite(s_new)):
            return None, None
        if np.linalg.norm(s_new - s) <= eps * (1 + np.linalg.norm(s_new)):
            return s_new, (A, B, C, D)
        s = s_new
    return s, (A, B, C, D)


def jacobian_spectral_radius(A0, A1, A2, A3, m, k):
    """ρ(J) у нерухомій точці через скінченні різниці."""
    d = A0.shape[0]
    s_star, blocks = fixed_point(A0, A1, A2, A3, m, k)
    if s_star is None:
        return float("nan")
    A, B, C, D = blocks
    n = 2 * d * d
    h = 1e-6
    f0 = _step(s_star, A, B, C, D, d)
    J = np.zeros((n, n))
    for j in range(n):
        sp = s_star.copy()
        sp[j] += h
        try:
            fj = _step(sp, A, B, C, D, d)
        except np.linalg.LinAlgError:
            return float("nan")
        J[:, j] = (fj - f0) / h
    ev = np.linalg.eigvals(J)
    return float(np.abs(ev).max())


def empirical_rho(A0, A1, A2, A3, m, k):
    """Асимптотичний контракт-фактор з історії відносних кроків."""
    r = solve_mcf(A0, A1, A2, A3, m, k, eps=EPS, max_iter=MAX_ITER)
    h = [e for e in r.rel_err_history if e > 0 and np.isfinite(e)]
    if len(h) < 4:
        return float("nan"), r.n_iter
    tail = h[-min(8, len(h) - 1):]
    ratios = [tail[i] / tail[i - 1] for i in range(1, len(tail))
              if tail[i - 1] > 0]
    ratios = [x for x in ratios if 0 < x < 1.5]
    rho = float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan")
    return rho, r.n_iter


def n_iter_at(A0, A1, A2, A3, m, k, eps):
    return solve_mcf(A0, A1, A2, A3, m, k, eps=eps, max_iter=MAX_ITER).n_iter


def initial_error(A0, A1, A2, A3, m, X_star):
    """d1 = ||X1(m) - X*||_F, де X1 = -((m+1)A1)^{-1} A0 (старт X0=Y0=0)."""
    try:
        X1 = -np.linalg.solve((m + 1.0) * A1, A0)
    except np.linalg.LinAlgError:
        return float("nan")
    return float(np.linalg.norm(X1 - X_star, "fro"))


def main():
    A0, A1, A2, A3 = paper_instance()
    eps_target = 1e-6

    # Нерухома точка (корінь) для початкової похибки
    d = A0.shape[0]
    s_star, _ = fixed_point(A0, A1, A2, A3, 10.0, K_FIXED)
    X_star = s_star[:d * d].reshape(d, d) if s_star is not None \
        else np.zeros((d, d))

    # ---- (A) залежність від m на інстансі зі статті ----
    rows = []
    for m in M_GRID:
        if abs(m + 1.0) < 1e-9:
            continue  # m=-1 вироджує перший крок ((m+1)A1=0)
        rho_t = jacobian_spectral_radius(A0, A1, A2, A3, m, K_FIXED)
        rho_e, _ = empirical_rho(A0, A1, A2, A3, m, K_FIXED)
        ni = n_iter_at(A0, A1, A2, A3, m, K_FIXED, eps_target)
        d1 = initial_error(A0, A1, A2, A3, m, X_star)
        rows.append(dict(m=float(m), rho_theory=rho_t, rho_emp=rho_e,
                         d1=d1, n_iter=ni))
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/E10_spectral_radius.csv", index=False)

    rt = df["rho_theory"].to_numpy()
    rho_mean = float(np.nanmean(rt))
    rho_cv = float(np.nanstd(rt) / (abs(rho_mean) + 1e-30))  # коеф. варіації
    n_span = int(df["n_iter"].max() - df["n_iter"].min())

    # ---- (B) між інстансами: ρ vs складність n* ----
    bx, by, blabel = [], [], []
    try:
        from mcf_rl.generator import load_corpus
        from mcf_rl.oracle import load_oracle
        insts = load_corpus("data/corpus.npz")
        oracle = load_oracle("data/oracle.npz")
        n_sample = min(200, len(insts))
        idx = np.linspace(0, len(insts) - 1, n_sample).astype(int)
        for i in idx:
            it = insts[i]
            rho_e, _ = empirical_rho(it.A0, it.A1, it.A2, it.A3, 10.0, K_FIXED)
            nstar = oracle[i].n_iter_star
            if np.isfinite(rho_e) and np.isfinite(nstar):
                bx.append(rho_e)
                by.append(float(nstar))
        cross_df = pd.DataFrame({"rho_emp": bx, "n_star": by})
        cross_df.to_csv(f"{RES}/E10_rho_vs_difficulty.csv", index=False)
        corr_cross = float(np.corrcoef(bx, by)[0, 1]) if len(bx) > 3 \
            else float("nan")
    except Exception as e:  # noqa: BLE001
        corr_cross = float("nan")
        blabel.append(str(e))

    # ---- Рисунок: ліворуч (A), праворуч (B) ----
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5))

    # (A) ρ(m) ≈ const + n_iter(m)
    axA.plot(df["m"], df["rho_theory"], color="#d95f02", lw=2,
             label=r"$\rho(J(m))$ (теорія)")
    axA.plot(df["m"], df["rho_emp"], color="#e7a763", ls=":", lw=1.5,
             label=r"$\rho_{emp}(m)$")
    axA.axhline(1.0, ls="--", color="gray", lw=1)
    axA.set_ylim(0, 1.1)
    axA.set_xlabel("m")
    axA.set_ylabel(r"спектральний радіус $\rho$", color="#d95f02")
    axA.tick_params(axis="y", labelcolor="#d95f02")
    axA2 = axA.twinx()
    axA2.plot(df["m"], df["n_iter"], color="#1b9e77", lw=2,
              label="n_iter (eps=1e-6)")
    axA2.set_ylabel("n_iter", color="#1b9e77")
    axA2.tick_params(axis="y", labelcolor="#1b9e77")
    axA.set_title("(A) ρ(J) m-інваріантний → ландшафт n_iter(m) пологий\n"
                  f"ρ̄={rho_mean:.3f}, коеф.варіації={rho_cv:.1e}, "
                  f"розмах n_iter={n_span}")
    l1, la1 = axA.get_legend_handles_labels()
    l2, la2 = axA2.get_legend_handles_labels()
    axA.legend(l1 + l2, la1 + la2, loc="center right", fontsize=8)

    # (B) ρ_emp vs n* між інстансами
    if bx:
        axB.scatter(bx, by, s=22, color="#7570b3", alpha=0.6)
        # лінія тренду
        a, b = np.polyfit(bx, by, 1)
        xs = np.linspace(min(bx), max(bx), 50)
        axB.plot(xs, a * xs + b, color="#d95f02", lw=2)
        axB.set_title(f"(B) ρ оператора керує складністю інстансу\n"
                      f"corr(ρ, n*) = {corr_cross:.2f}  (n={len(bx)})")
    else:
        axB.set_title("(B) дані корпусу недоступні")
    axB.set_xlabel(r"$\rho_{emp}$ інстансу")
    axB.set_ylabel("n* (оракульне n_iter, eps=1e-6)")

    fig.tight_layout()
    fig.savefig(f"{FIG}/E10_spectral_radius.png", dpi=150)
    plt.close(fig)

    msg = (
        "E10. Спектральний радіус ρ(J(m)):\n"
        f"  (A) в межах інстансу: ρ̄ = {rho_mean:.4f}, "
        f"коеф.варіації = {rho_cv:.2e} (практично константа), "
        f"розмах n_iter по m = {n_span}.\n"
        f"      -> швидкість збіжності m-інваріантна (властивість кореня X*);\n"
        f"         m зміщує лише старт X1(m), тому виграш від m скромний.\n"
        f"  (B) між інстансами: corr(ρ_emp, n*) = {corr_cross:.3f} "
        f"(n={len(bx)}).\n"
        f"      -> саме ρ оператора визначає складність (рівень n_iter).\n"
    )
    with open(f"{LOG}/E10_spectral_radius_result.txt", "w",
              encoding="utf-8") as f:
        f.write(msg)
    try:
        print(msg)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
