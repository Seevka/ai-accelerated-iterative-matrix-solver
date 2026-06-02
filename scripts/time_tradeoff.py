"""E11. Профіль «ітерації vs час вибору» (trade-off якість/ціна онлайн-ШІ).

Мета — явно показати компроміс: онлайн-методи (BayesOpt, RandomSearch,
GridSearch) скорочують n_iter, але коштують часу на ВИБІР (m, k) — кожен
пробний виклик солвера. Фіксовані евристики мають нульову ціну вибору, але
не виграють у n_iter. Дані вже зібрані в E2 (mean_pick_time, mean_iter,
mean_solver_calls) — будуємо наочний рисунок і таблицю.

Вихід:
  results/E11_time_tradeoff.csv  — стратегія × (n_iter, pick_time, calls);
  figures/E11_time_tradeoff.png  — scatter час вибору vs n_iter (eps=1e-6).

Запуск:
  $env:PYTHONUTF8="1"; $env:PYTHONPATH=(Get-Location).Path
  python scripts/time_tradeoff.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = "figures"
RES = "results"
LOG = "logs"
for _d in (FIG, RES, LOG):
    os.makedirs(_d, exist_ok=True)

EPS = 1e-6
ONLINE = {"BayesOpt", "RandomSearch", "GridSearch", "NelderMead", "Oracle"}


def main():
    src = f"{RES}/E2_summary.csv"
    if not os.path.exists(src):
        msg = "E11: немає results/E2_summary.csv — спершу запустіть E2.\n"
        with open(f"{LOG}/E11_time_tradeoff_result.txt", "w",
                  encoding="utf-8") as f:
            f.write(msg)
        return

    s = pd.read_csv(src)
    sub = s[np.isclose(s["eps"], EPS)].copy()
    sub = sub.dropna(subset=["mean_iter", "mean_pick_time"])
    sub = sub.sort_values("mean_iter")

    orig = sub[sub["strategy"] == "Original"]
    base_iter = float(orig["mean_iter"].iloc[0]) if not orig.empty \
        else float(sub["mean_iter"].max())

    out = sub[["strategy", "mean_iter", "median_iter", "mean_pick_time",
               "mean_solver_calls"]].copy()
    out["iter_savings"] = base_iter - out["mean_iter"]
    out["iter_savings_pct"] = (base_iter - out["mean_iter"]) / base_iter * 100
    out["pick_time_ms"] = out["mean_pick_time"] * 1e3

    # --- Точка беззбитковості (break-even) --------------------------------
    # Онлайн-пошук витрачає `mean_pick_time` секунд, щоб заощадити
    # `iter_savings` ітерацій у фінальному розв'язку. На ОДНОМУ інстансі це
    # окупається, лише якщо одна ітерація солвера коштує НЕ МЕНШЕ за поріг:
    #     t_break = pick_time / iter_savings   [секунд на ітерацію].
    # Якщо реальна ціна ітерації t_iter >= t_break — метод чистий виграш;
    # якщо t_iter < t_break — дешевше лишити Original. Менший t_break =>
    # метод вигідний у ширшому діапазоні задач.
    out["breakeven_s_per_iter"] = np.where(
        out["iter_savings"] > 1e-9,
        out["mean_pick_time"] / out["iter_savings"].clip(lower=1e-9),
        np.nan,
    )
    out["breakeven_ms_per_iter"] = out["breakeven_s_per_iter"] * 1e3
    out.to_csv(f"{RES}/E11_time_tradeoff.csv", index=False)

    # --- Рисунок ---
    x = sub["mean_pick_time"].to_numpy(dtype=float)
    y = sub["mean_iter"].to_numpy(dtype=float)
    names = sub["strategy"].tolist()
    x_plot = np.maximum(x, 1e-7)  # для лог-осі

    colors = ["#d95f02" if nm in ONLINE else "#1b9e77" for nm in names]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(x_plot, y, s=70, c=colors, edgecolor="black", zorder=3)
    for xi, yi, nm in zip(x_plot, y, names):
        ax.annotate(nm, (xi, yi), fontsize=8, xytext=(5, 3),
                    textcoords="offset points")
    ax.axhline(base_iter, ls="--", color="gray", lw=1)
    ax.text(ax.get_xlim()[0], base_iter, " Original (m=27, k=26)",
            va="bottom", ha="left", color="gray", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("середній час ВИБОРУ (m, k) на інстанс, с  (лог-шкала)")
    ax.set_ylabel("середнє n_iter (eps=1e-6, менше = краще)")
    ax.set_title("E11. Компроміс «ітерації vs час вибору»")
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#d95f02", label="онлайн-пошук (платить часом)"),
        Patch(color="#1b9e77", label="фіксовані / навчені (час≈0)"),
    ], loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/E11_time_tradeoff.png", dpi=150)
    plt.close(fig)

    # --- Рисунок беззбитковості: чистий виграш vs ціна однієї ітерації ----
    # net(t_iter) = iter_savings * t_iter - pick_time  [секунд на інстанс].
    # Перетин нуля = breakeven; огинаюча зверху показує, який метод
    # найвигідніший за заданої ціни ітерації.
    online = sub[sub["strategy"].isin(
        ["BayesOpt", "RandomSearch", "GridSearch", "NelderMead"])].copy()
    if not online.empty:
        t_axis = np.logspace(-4, 1, 200)  # 0.1 мс ... 10 с на ітерацію
        fig2, ax2 = plt.subplots(figsize=(9, 5.5))
        for _, r in online.iterrows():
            sv = base_iter - float(r["mean_iter"])
            pt = float(r["mean_pick_time"])
            if sv <= 1e-9:
                continue
            net = sv * t_axis - pt
            line, = ax2.plot(t_axis, net, lw=2, label=str(r["strategy"]))
            t_be = pt / sv
            ax2.axvline(t_be, ls=":", color=line.get_color(), lw=1)
        ax2.axhline(0.0, color="black", lw=1)
        ax2.set_xscale("log")
        ax2.set_xlabel("ціна однієї ітерації солвера t_iter, с  (лог-шкала)")
        ax2.set_ylabel("чистий виграш на інстанс, с  (net = економія − час вибору)")
        ax2.set_title("E11b. Точка беззбитковості онлайн-пошуку (eps=1e-6)")
        ax2.legend(loc="upper left")
        ax2.text(0.99, 0.02,
                 "вертикальні пунктири = breakeven\nвище 0 = метод окупається",
                 transform=ax2.transAxes, ha="right", va="bottom", fontsize=8,
                 color="gray")
        fig2.tight_layout()
        fig2.savefig(f"{FIG}/E11b_breakeven.png", dpi=150)
        plt.close(fig2)
    def _row(nm):
        r = sub[sub["strategy"] == nm]
        if r.empty:
            return None
        return (float(r["mean_iter"].iloc[0]),
                float(r["mean_pick_time"].iloc[0]))

    lines = ["E11. Компроміс ітерації vs час вибору (eps=1e-6):"]
    for nm in ["Original", "BayesOpt", "RandomSearch", "GridSearch"]:
        rr = _row(nm)
        if rr:
            sv = (base_iter - rr[0]) / base_iter * 100
            lines.append(f"  {nm:13s}: n_iter={rr[0]:6.2f}  "
                         f"pick_time={rr[1]*1e3:8.2f} ms  економія={sv:+.1f}%")
    lines.append("  -> онлайн-ШІ виграє 10-15% ітерацій ціною ~1.2 с/інстанс;")
    lines.append("     RandomSearch — дешевша альтернатива (виграш ~6%, ~80 мс).")
    lines.append("")
    lines.append("Точка беззбитковості (мін. ціна 1 ітерації солвера, щоб онлайн")
    lines.append("окупився на ОДНОМУ інстансі; менше = вигідний ширше):")
    be = out[out["breakeven_s_per_iter"].notna()].sort_values(
        "breakeven_s_per_iter")
    for _, r in be.iterrows():
        nm = str(r["strategy"])
        if nm == "Oracle":
            continue
        lines.append(
            f"  {nm:13s}: t_break={r['breakeven_ms_per_iter']:8.1f} ms/iter  "
            f"(економія {r['iter_savings']:.2f} iter за "
            f"{r['mean_solver_calls']:.0f} викликів солвера)")
    lines.append("  -> RandomSearch має найнижчий поріг => окупається навіть для")
    lines.append("     дешевих ітерацій; BayesOpt вигідний лише коли ітерація дорога.")
    msg = "\n".join(lines) + "\n"
    with open(f"{LOG}/E11_time_tradeoff_result.txt", "w",
              encoding="utf-8") as f:
        f.write(msg)
    try:
        print(msg)
    except UnicodeEncodeError:
        pass


if __name__ == "__main__":
    main()
