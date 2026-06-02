"""Запустити повний набір експериментів E1-E13 і зберегти CSV у results/."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from mcf_rl.experiments import (
    experiment_E1, experiment_E2, experiment_E3, experiment_E4,
    experiment_E5, experiment_E7, experiment_E8,
)
from mcf_rl.features import extract_features
from mcf_rl.generator import load_corpus
from mcf_rl.oracle import load_oracle
from mcf_rl.strategies import (
    NaiveStrategy, OriginalStrategy, SurrogateStrategy,
    ClassifierEnsembleStrategy, BayesOptStrategy, OracleStrategy, RLStrategy,
    MeanPredictorStrategy, GridSearchStrategy, RandomSearchStrategy,
    NelderMeadStrategy, HeuristicStrategy, KNNRegressorStrategy,
)
from mcf_rl.surrogate import load_bundle, Standardizer


RESULTS = "results"
os.makedirs(RESULTS, exist_ok=True)


def _save(df: pd.DataFrame, name: str):
    path = os.path.join(RESULTS, name)
    df.to_csv(path, index=False)
    print(f"  Збережено: {path}  (рядків: {len(df)})")


def _summary_converged(df: pd.DataFrame) -> pd.DataFrame:
    """Зведення (strategy, eps): mean/median n_iter лише по converged==1,
    плюс success_rate по всіх запусках. Якщо у стратегії нуль успіхів —
    mean/median = NaN, success = 0.
    """
    rows = []
    for (s, eps), sub in df.groupby(["strategy", "eps"]):
        ok = sub[sub["converged"] == 1]
        rows.append(dict(
            strategy=s, eps=eps,
            mean_iter=float(ok["n_iter"].mean()) if len(ok) else float("nan"),
            median_iter=float(ok["n_iter"].median()) if len(ok) else float("nan"),
            # Нев'язка рівняння ||A3 X^3 + A2 X^2 + A1 X + A0|| на знайденому
            # розв'язку — підтверджує, що "converged" дає правильний корінь,
            # а не лише малий крок ||X - X_prev||.
            mean_residual=(float(ok["residual"].mean())
                           if len(ok) and "residual" in ok else float("nan")),
            median_residual=(float(ok["residual"].median())
                             if len(ok) and "residual" in ok else float("nan")),
            # Астрономічний час вибору (m, k) на інстанс — ціна стратегії.
            mean_pick_time=(float(sub["pick_time"].mean())
                            if "pick_time" in sub else float("nan")),
            mean_solver_calls=(float(sub["solver_calls"].mean())
                               if "solver_calls" in sub else 1.0),
            success=float(sub["converged"].mean()),
            n=int(len(sub)),
            n_converged=int(len(ok)),
        ))
    return pd.DataFrame(rows).sort_values(["eps", "mean_iter"])


def _build_strategies(insts_train, X_train, y_train, oracle_results,
                      bundle, rl_bundle):
    strategies = {}
    # --- Тривіальні / фіксовані ---
    strategies["Naive"] = NaiveStrategy()
    strategies["Original"] = OriginalStrategy()
    # --- Додаткові НЕОПТИМАЛЬНІ фіксовані пари (m, k) ---
    # Свідомо взяті далеко від оптимуму, щоб показати, скільки ітерацій
    # коштує поганий вибір параметрів проти Oracle / AI.
    strategies["Fixed_m0_k0"] = NaiveStrategy(m=0.0, k=0.0)
    strategies["Fixed_m5_k5"] = NaiveStrategy(m=5.0, k=5.0)
    strategies["Fixed_m50_k50"] = NaiveStrategy(m=50.0, k=50.0)
    strategies["Fixed_mNeg5_k20"] = NaiveStrategy(m=-5.0, k=20.0)
    strategies["MeanPredictor"] = MeanPredictorStrategy.fit(
        y_train[:, 0], y_train[:, 1]
    )
    strategies["Heuristic"] = HeuristicStrategy()
    # --- Не-AI пошукові (бюджет 25 викликів солвера на інстанс) ---
    strategies["GridSearch"] = GridSearchStrategy(n_calls=25)
    strategies["RandomSearch"] = RandomSearchStrategy(n_calls=25, seed=0)
    strategies["NelderMead"] = NelderMeadStrategy(
        start=(10.0, 10.0), max_iter_opt=25,
    )
    strategies["BayesOpt"] = BayesOptStrategy(n_calls=25)
    # --- ML / AI ---
    strategies["kNN"] = KNNRegressorStrategy.fit(
        X_train, y_train[:, 0], y_train[:, 1], n_neighbors=10
    )
    strategies["EnsembleClassif"] = ClassifierEnsembleStrategy.fit(
        X_train, y_train[:, 0], y_train[:, 1]
    )
    strategies["SurrogateMLP"] = SurrogateStrategy(bundle)
    if rl_bundle is not None:
        strategies["RL_SAC"] = rl_bundle
    # --- Референсний офлайновий орієнтир ---
    strategies["Oracle"] = OracleStrategy(
        m_star=np.array([r.m_star for r in oracle_results]),
        k_star=np.array([r.k_star for r in oracle_results]),
    )
    return strategies


def _try_load_rl(x_std):
    try:
        from stable_baselines3 import SAC
    except ImportError:
        return None
    path_best = "models/best_model.zip"
    path_final = "models/sac_final.zip"
    path = path_best if os.path.exists(path_best) else (
        path_final if os.path.exists(path_final) else None
    )
    if path is None:
        print("  (RL модель не знайдена — пропускаємо стратегію RL_SAC)")
        return None
    print(f"  Завантаження RL з {path}")
    model = SAC.load(path)
    # Повноцінний роллаут політики у MatrixMCFEnv (як вона навчалася):
    # на кожному кроці агент бачить (ознаки, історію Δ, поточні m/k, progress)
    # і обирає Δ(m, k). pick() повертає фінальні (m, k) епізоду.
    return RLStrategy(model, x_std, env_cfg=None)


def main():
    print("=" * 70)
    print("E1: відтворення оригінальної статті")
    print("=" * 70)
    df_e1 = experiment_E1()
    print(df_e1.to_string(index=False))
    _save(df_e1, "E1_repro.csv")

    print("\nЗавантаження даних...")
    insts = load_corpus("data/corpus.npz")
    oracle = load_oracle("data/oracle.npz")
    splits = np.load("data/splits.npz")
    train_idx, val_idx, test_idx = splits["train"], splits["val"], splits["test"]

    X = np.stack([extract_features(it) for it in insts], axis=0)
    y = np.stack([[r.m_star, r.k_star] for r in oracle], axis=0)

    bundle = load_bundle("models/surrogate.pt")

    rl_xstd = None
    if os.path.exists("models/rl_xstd.npz"):
        z = np.load("models/rl_xstd.npz")
        rl_xstd = Standardizer(mean=z["mean"], std=z["std"])
    rl_strat = _try_load_rl(rl_xstd) if rl_xstd is not None else None

    test_insts = [insts[i] for i in test_idx]
    oracle_test = [oracle[i] for i in test_idx]

    strategies = _build_strategies(
        [insts[i] for i in train_idx],
        X[train_idx], y[train_idx],
        oracle_test, bundle, rl_strat,
    )

    print("\n" + "=" * 70)
    print(f"E2: бенчмарк стратегій на тесті (N={len(test_insts)})")
    print("=" * 70)
    df_e2 = experiment_E2(
        test_insts,
        test_indices_in_oracle=list(range(len(test_insts))),
        strategies=strategies,
        eps_list=(1e-3, 1e-6, 1e-9),
        verbose=True,
    )
    _save(df_e2, "E2_benchmark.csv")
    # Зведення: середнє/медіану рахуємо ЛИШЕ по збіжних запусках,
    # щоб штраф за розбіжність (n_iter = max_iter) не зміщував середнє.
    # Окремо звітуємо success_rate.
    summary = _summary_converged(df_e2)
    print(summary.to_string(index=False))
    _save(summary, "E2_summary.csv")

    print("\n" + "=" * 70)
    print("E3: розподіл оракульних (m*, k*)")
    print("=" * 70)
    df_e3 = experiment_E3(
        m_star=np.array([r.m_star for r in oracle]),
        k_star=np.array([r.k_star for r in oracle]),
    )
    _save(df_e3, "E3_oracle_mk.csv")

    print("\n" + "=" * 70)
    print("E4: теплові карти структури простору рішень")
    print("=" * 70)
    grids = np.stack([r.grid for r in oracle], axis=0)
    n_iter_star = np.array([r.n_iter_star for r in oracle])
    e4 = experiment_E4(insts, grids, n_iter_star)
    np.savez(os.path.join(RESULTS, "E4_heatmaps.npz"),
             indices=e4["indices"],
             grids=e4["grids"],
             n_iter_star=e4["n_iter_star"],
             grid_m=oracle[0].grid_m,
             grid_k=oracle[0].grid_k)
    print(f"  Збережено: results/E4_heatmaps.npz")

    print("\n" + "=" * 70)
    print("E5: криві збіжності (5 інстансів)")
    print("=" * 70)
    sample_ids = list(range(min(5, len(test_insts))))
    df_e5 = experiment_E5(
        test_insts, sample_ids, strategies,
        test_indices_in_oracle=list(range(len(test_insts))),
        eps=1e-9, max_iter=200,
    )
    _save(df_e5, "E5_curves.csv")

    # E6: повторюємо E2 на OOD
    if os.path.exists("data/corpus_ood.npz") and os.path.exists("data/oracle_ood.npz"):
        print("\n" + "=" * 70)
        print("E6: OOD-генералізація")
        print("=" * 70)
        ood_insts = load_corpus("data/corpus_ood.npz")
        ood_oracle = load_oracle("data/oracle_ood.npz")
        ood_strats = _build_strategies(
            [insts[i] for i in train_idx],
            X[train_idx], y[train_idx],
            ood_oracle, bundle, rl_strat,
        )
        df_e6 = experiment_E2(
            ood_insts,
            test_indices_in_oracle=list(range(len(ood_insts))),
            strategies=ood_strats,
            eps_list=(1e-3, 1e-6, 1e-9),
            verbose=True,
        )
        _save(df_e6, "E6_ood.csv")
        summary6 = _summary_converged(df_e6)
        _save(summary6, "E6_summary.csv")
        print(summary6.to_string(index=False))

    print("\n" + "=" * 70)
    print("E7: чутливість BayesOpt до бюджету")
    print("=" * 70)
    e7_subset = test_insts[:min(50, len(test_insts))]
    df_e7 = experiment_E7(
        e7_subset,
        n_calls_list=(10, 15, 25, 40),
        eps=1e-6, verbose=True,
    )
    _save(df_e7, "E7_budget.csv")

    print("\n" + "=" * 70)
    print("E8: масштабованість за розміром матриць d")
    print("=" * 70)
    df_e8 = experiment_E8(
        d_list=(3, 5, 8), n_per_d=30, eps=1e-6, verbose=True,
    )
    _save(df_e8, "E8_scaling.csv")
    s8 = (df_e8[df_e8["converged"] == 1]
          .groupby(["d", "strategy"])
          .agg(mean_iter=("n_iter", "mean"),
               mean_pick_time=("pick_time", "mean"),
               mean_solver_calls=("solver_calls", "mean"),
               success=("converged", "mean"))
          .reset_index())
    _save(s8, "E8_summary.csv")
    print(s8.to_string(index=False))

    print("\nУсі експерименти завершено. Результати у results/")


if __name__ == "__main__":
    main()
