"""Згенерувати графіки до експериментів у figures/."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="paper")
FIG = "figures"
RES = "results"
os.makedirs(FIG, exist_ok=True)


# --- E1 ---------------------------------------------------------------------
def plot_E1():
    df = pd.read_csv(f"{RES}/E1_repro.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["eps_pow"], df["n_iter"], "o-", lw=2)
    ax.set_xlabel("Точність  eps = 10^{-n}")
    ax.set_ylabel("Кількість ітерацій")
    ax.set_title("E1: відтворення оригінальної статті (m=27, k=26)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E1_repro.png", dpi=150)
    plt.close(fig)


# --- E2 ---------------------------------------------------------------------
def plot_E2():
    df = pd.read_csv(f"{RES}/E2_benchmark.csv")
    # Бокс-плот n_iter за стратегіями для eps=1e-6.
    sub = df[(df["eps"] == 1e-6) & (df["converged"] == 1)]
    fig, ax = plt.subplots(figsize=(8, 5))
    order = (sub.groupby("strategy")["n_iter"].mean()
                .sort_values().index.tolist())
    sns.boxplot(data=sub, x="strategy", y="n_iter", order=order, ax=ax)
    ax.set_title("E2: розподіл n_iter за стратегіями (eps=1e-6)")
    ax.set_xlabel("Стратегія")
    ax.set_ylabel("Кількість ітерацій")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(f"{FIG}/E2_boxplot.png", dpi=150)
    plt.close(fig)

    # Лінійчатий: середнє n_iter vs eps
    summary = pd.read_csv(f"{RES}/E2_summary.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for s, sub in summary.groupby("strategy"):
        sub = sub.sort_values("eps", ascending=False)
        ax.plot(-np.log10(sub["eps"]), sub["mean_iter"], "o-", label=s, lw=2)
    ax.set_xlabel("-log10(eps)")
    ax.set_ylabel("Середнє n_iter")
    ax.set_title("E2: середнє n_iter vs цільова точність")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/E2_mean_vs_eps.png", dpi=150)
    plt.close(fig)


# --- E3 ---------------------------------------------------------------------
def plot_E3():
    df = pd.read_csv(f"{RES}/E3_oracle_mk.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df["m_star"], bins=40, ax=axes[0], kde=True)
    axes[0].set_title("Розподіл m*")
    axes[0].set_xlabel("m*")
    sns.histplot(df["k_star"], bins=40, ax=axes[1], kde=True, color="orange")
    axes[1].set_title("Розподіл k*")
    axes[1].set_xlabel("k*")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E3_mk_hist.png", dpi=150)
    plt.close(fig)

    # 2D щільність
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.kdeplot(data=df, x="m_star", y="k_star", fill=True, ax=ax, cmap="Blues")
    ax.scatter(df["m_star"], df["k_star"], s=4, alpha=0.4, color="steelblue")
    ax.set_title("E3: спільна щільність (m*, k*)")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E3_mk_kde.png", dpi=150)
    plt.close(fig)


# --- E4 ---------------------------------------------------------------------
def plot_E4():
    z = np.load(f"{RES}/E4_heatmaps.npz")
    grids = z["grids"]
    grid_m, grid_k = z["grid_m"], z["grid_k"]
    n_star = z["n_iter_star"]
    titles = ["легкий", "середній", "складний"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, g, t, n in zip(axes, grids, titles, n_star):
        # Кліп для читабельності.
        gc = np.clip(g, 0, np.percentile(g, 90))
        im = ax.imshow(gc.T, origin="lower",
                       extent=(grid_m[0], grid_m[-1], grid_k[0], grid_k[-1]),
                       aspect="auto", cmap="viridis_r")
        ax.set_title(f"{t}  (n*={n})")
        ax.set_xlabel("m"); ax.set_ylabel("k")
        plt.colorbar(im, ax=ax, label="n_iter")
    fig.suptitle("E4: n_iter(m, k) — горизонтальні смуги підтверджують інваріантність відносно k")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E4_heatmaps.png", dpi=150)
    plt.close(fig)


# --- E5 ---------------------------------------------------------------------
def plot_E5():
    df = pd.read_csv(f"{RES}/E5_curves.csv")
    n_inst = df["instance"].nunique()
    fig, axes = plt.subplots(1, n_inst, figsize=(4 * n_inst, 4), sharey=True)
    if n_inst == 1:
        axes = [axes]
    for ax, (inst_id, sub) in zip(axes, df.groupby("instance")):
        for s, ssub in sub.groupby("strategy"):
            ax.semilogy(ssub["iter"], ssub["rel_err"], label=s, lw=1.5)
        ax.set_title(f"інстанс #{inst_id}")
        ax.set_xlabel("ітерація")
    axes[0].set_ylabel("rel. крок ||X-X_prev||/||X||")
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.suptitle("E5: криві збіжності")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E5_curves.png", dpi=150)
    plt.close(fig)


# --- E6 ---------------------------------------------------------------------
def plot_E6():
    p = f"{RES}/E6_summary.csv"
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7, 5))
    for s, sub in df.groupby("strategy"):
        sub = sub.sort_values("eps", ascending=False)
        ax.plot(-np.log10(sub["eps"]), sub["mean_iter"], "o-", label=s, lw=2)
    ax.set_xlabel("-log10(eps)")
    ax.set_ylabel("Середнє n_iter (OOD)")
    ax.set_title("E6: OOD-генералізація")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/E6_ood.png", dpi=150)
    plt.close(fig)


# --- E7 ---------------------------------------------------------------------
def plot_E7():
    df = pd.read_csv(f"{RES}/E7_budget.csv")
    summary = df.groupby("n_calls").agg(
        mean_iter=("n_iter", "mean"),
        mean_solver_calls=("solver_calls", "mean"),
        success=("converged", "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(summary["n_calls"], summary["mean_iter"], "o-", lw=2,
            label="середнє n_iter")
    ax2 = ax.twinx()
    ax2.plot(summary["n_calls"], summary["mean_solver_calls"], "s--",
             color="orange", lw=2, label="виклики солвера")
    ax.set_xlabel("Бюджет викликів BO (n_calls)")
    ax.set_ylabel("Середнє n_iter після вибору")
    ax2.set_ylabel("Середня кількість викликів солвера")
    ax.set_title("E7: чутливість BayesOpt до бюджету")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E7_budget.png", dpi=150)
    plt.close(fig)


# --- E8 ---------------------------------------------------------------------
def plot_E8():
    df = pd.read_csv(f"{RES}/E8_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Зліва: якість (n_iter) vs d.
    for s, sub in df.groupby("strategy"):
        sub = sub.sort_values("d")
        axes[0].plot(sub["d"], sub["mean_iter"], "o-", lw=2, label=s)
    axes[0].set_xlabel("розмір d")
    axes[0].set_ylabel("середнє n_iter")
    axes[0].set_title("E8: якість vs розмір")
    axes[0].legend(fontsize=8)
    # Справа: ціна (час вибору) vs d.
    for s, sub in df.groupby("strategy"):
        sub = sub.sort_values("d")
        axes[1].plot(sub["d"], sub["mean_pick_time"], "s--", lw=2, label=s)
    axes[1].set_xlabel("розмір d")
    axes[1].set_ylabel("середній час вибору (с)")
    axes[1].set_title("E8: ціна vs розмір")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/E8_scaling.png", dpi=150)
    plt.close(fig)


def main():
    for fn in (plot_E1, plot_E2, plot_E3, plot_E4, plot_E5, plot_E6, plot_E7,
               plot_E8):
        try:
            fn()
            print(f"  OK: {fn.__name__}")
        except FileNotFoundError as e:
            print(f"  пропущено {fn.__name__}: {e}")
        except Exception as e:
            print(f"  ПОМИЛКА у {fn.__name__}: {e}")
    print(f"\nГрафіки збережено в {FIG}/")


if __name__ == "__main__":
    main()
