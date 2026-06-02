"""Публікаційні рисунки для дисертації (три ключові тези).

Рисунки:
  F1  figures/F_predictability_corr.png — |corr(ознака, m*)| топ-N
       (база + спектральні) + анотація R² → доводить НЕпередбачуваність m*.
  F2  figures/F_pareto.png — ціна (виклики солвера) vs якість (n_iter)
       за стратегіями при eps=1e-6, з виділеним Парето-фронтом.
Таблиці:
  results/predictability.csv — corr усіх ознак + R² (лінійна, RF).

Запуск:
  $env:PYTHONUTF8="1"; $env:PYTHONPATH=(Get-Location).Path
  python scripts/make_paper_figures.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mcf_rl.generator import load_corpus
from mcf_rl.oracle import load_oracle
from mcf_rl.features import extract_features
from scripts.diag_spectral import spectral_features

FIG = "figures"
RES = "results"
os.makedirs(FIG, exist_ok=True)


def _base_feature_matrix(insts):
    return np.stack([extract_features(it) for it in insts], axis=0)


def _spectral_matrix(insts):
    rows = [spectral_features(it.A0, it.A1, it.A2, it.A3) for it in insts]
    names = list(rows[0].keys())
    F = np.array([[r[n] for n in names] for r in rows], dtype=float)
    F[~np.isfinite(F)] = 0.0
    return F, names


def _corr(col, y):
    if np.std(col) < 1e-12:
        return 0.0
    c = np.corrcoef(col, y)[0, 1]
    return c if np.isfinite(c) else 0.0


def _r2_linear(F, y):
    Fz = (F - F.mean(0)) / (F.std(0) + 1e-12)
    Fz = np.column_stack([Fz, np.ones(len(Fz))])
    coef, *_ = np.linalg.lstsq(Fz, y, rcond=None)
    pred = Fz @ coef
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def _r2_rf(F, y):
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import cross_val_score
        rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=0)
        s = cross_val_score(rf, F, y, cv=5, scoring="r2")
        return float(s.mean()), float(s.std())
    except Exception:
        return float("nan"), float("nan")


def fig_predictability():
    insts = load_corpus("data/corpus.npz")
    oracle = load_oracle("data/oracle.npz")
    m = np.array([r.m_star for r in oracle])

    Xb = _base_feature_matrix(insts)
    Xs, snames = _spectral_matrix(insts)
    bnames = [f"base[{j}]" for j in range(Xb.shape[1])]

    # Кореляції
    rows = []
    for j in range(Xb.shape[1]):
        rows.append((bnames[j], "base", _corr(Xb[:, j], m)))
    for j in range(Xs.shape[1]):
        rows.append((snames[j], "spectral", _corr(Xs[:, j], m)))
    corr_df = pd.DataFrame(rows, columns=["feature", "group", "corr"])
    corr_df["abscorr"] = corr_df["corr"].abs()
    corr_df = corr_df.sort_values("abscorr", ascending=False).reset_index(drop=True)

    # R²
    Fall = np.column_stack([Xb, Xs])
    r2_lin = _r2_linear(Fall, m)
    r2_rf_mean, r2_rf_std = _r2_rf(Fall, m)

    corr_df.to_csv(f"{RES}/predictability.csv", index=False)

    # --- Рисунок ---
    top = corr_df.head(15).iloc[::-1]
    colors = ["#d95f02" if g == "spectral" else "#1b9e77"
              for g in top["group"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["abscorr"], color=colors)
    ax.axvline(0.1, ls="--", color="gray", lw=1)
    ax.set_xlabel("|корелляція з m*|")
    ax.set_title("Передбачуваність m* зі статичних ознак інстансу")
    txt = (f"Макс |corr| = {corr_df['abscorr'].iloc[0]:.3f}\n"
           f"Лінійна регресія R² = {r2_lin:.3f}\n"
           f"RandomForest CV R² = {r2_rf_mean:.3f} ± {r2_rf_std:.3f}\n"
           f"(R²≤0 ⇒ гірше за константу)")
    ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, bbox=dict(boxstyle="round", fc="#fff3cd", ec="gray"))
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#1b9e77", label="базові ознаки"),
        Patch(color="#d95f02", label="спектральні ознаки"),
    ], loc="lower right", bbox_to_anchor=(1.0, 0.30))
    fig.tight_layout()
    fig.savefig(f"{FIG}/F_predictability_corr.png", dpi=150)
    plt.close(fig)
    return dict(max_abscorr=float(corr_df["abscorr"].iloc[0]),
                r2_lin=float(r2_lin), r2_rf=r2_rf_mean)


def _pareto_front(x, y):
    """Парето-мінімум по обох осях (менше = краще). Повертає булеву маску."""
    idx = np.argsort(x)
    front = np.zeros(len(x), dtype=bool)
    best_y = np.inf
    for i in idx:
        if y[i] < best_y - 1e-9:
            front[i] = True
            best_y = y[i]
    return front


def fig_pareto(eps: float = 1e-6):
    s = pd.read_csv(f"{RES}/E2_summary.csv")
    sub = s[s["eps"] == eps].copy()
    if sub.empty:
        print("  (немає E2_summary для Pareto)")
        return None
    sub = sub.dropna(subset=["mean_iter"])
    x = sub["mean_solver_calls"].to_numpy(dtype=float)
    y = sub["mean_iter"].to_numpy(dtype=float)
    names = sub["strategy"].tolist()
    front = _pareto_front(x, y)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x[~front], y[~front], s=60, color="#7570b3",
               label="стратегії", zorder=3)
    ax.scatter(x[front], y[front], s=90, color="#d95f02",
               edgecolor="black", label="Парето-фронт", zorder=4)
    # лінія фронту
    order = np.argsort(x[front])
    ax.plot(x[front][order], y[front][order], "--", color="#d95f02", lw=1.5)
    for xi, yi, nm in zip(x, y, names):
        ax.annotate(nm, (xi, yi), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("Середня к-ть викликів солвера на інстанс (ціна)")
    ax.set_ylabel("Середнє n_iter (якість, менше = краще)")
    ax.set_title(f"Ціна vs якість вибору (m, k), eps={eps:.0e}")
    ax.set_xscale("log")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/F_pareto.png", dpi=150)
    plt.close(fig)
    return dict(pareto=[names[i] for i in range(len(names)) if front[i]])


def main():
    out = []
    p = fig_predictability()
    out.append(f"[F_predictability_corr.png] max|corr|={p['max_abscorr']:.3f} "
               f"R2_lin={p['r2_lin']:.3f} R2_rf={p['r2_rf']:.3f}")
    q = fig_pareto()
    if q:
        out.append(f"[F_pareto.png] Парето-фронт: {', '.join(q['pareto'])}")
    text = "\n".join(out)
    with open("logs/paper_figures_result.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    try:
        print(text)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
