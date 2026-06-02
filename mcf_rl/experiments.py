"""Експерименти E1-E13 для статті.

E1  Відтворення оригінальної статті (одна задача, eps = 10^-1..10^-11).
E2  Бенчмарк 17 стратегій × 3 точності на тестовій підмножині.
E3  Розподіл референсних (m*, k*) — гістограма + KDE.
E4  Структура простору рішень — теплові карти n_iter(m, k) для типових
    інстансів (легкого, середнього, складного).
E5  Криві збіжності — рівень нев'язки vs ітерація для всіх стратегій
    на 5 репрезентативних інстансах.
E6  OOD-генералізація — ті ж 17 стратегій на OOD-корпусі.
E7  Чутливість до бюджету — кількість викликів солвера vs середній
    n_iter (особливо для BayesOpt).

Кожна функція повертає `pandas.DataFrame` з результатами; runner зберігає
у `results/eN.csv` і друкує зведення.
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .generator import Instance
from .original_repro import get_original_problem, original_outer_loop
from .solver import solve_mcf
from .strategies import Strategy, OracleStrategy


# ---------------------------------------------------------------------------
# Загальна оцінка стратегії
# ---------------------------------------------------------------------------

def evaluate_pick(
    inst: Instance, m: float, k: float,
    eps: float, max_iter: int = 300,
) -> Dict[str, float]:
    res = solve_mcf(
        inst.A0, inst.A1, inst.A2, inst.A3, m=m, k=k,
        eps=eps, max_iter=max_iter, record_history=False,
    )
    return dict(
        n_iter=res.n_iter, converged=int(res.converged),
        residual=res.final_residual,
        reason=res.failure_reason or "ok",
    )


# ---------------------------------------------------------------------------
# E1: Відтворення оригіналу
# ---------------------------------------------------------------------------

def experiment_E1() -> pd.DataFrame:
    p = get_original_problem()
    out = original_outer_loop(
        p["A0"], p["A1"], p["A2"], p["A3"],
        m=p["m"], k=p["k"], max_count_iter=p["max_iter"], n_max=11,
    )
    rows = [dict(eps_pow=i+1, eps=eps, n_iter=n, residual=r)
            for i, (n, eps, r) in enumerate(out)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E2: Бенчмарк стратегій
# ---------------------------------------------------------------------------

def experiment_E2(
    test_instances: Sequence[Instance],
    test_indices_in_oracle: Sequence[int],
    strategies: Dict[str, Strategy],
    eps_list: Sequence[float] = (1e-3, 1e-6, 1e-9),
    max_iter: int = 300,
    verbose: bool = True,
) -> pd.DataFrame:
    rows: List[dict] = []
    for s_name, strat in strategies.items():
        if verbose:
            print(f"  E2: стратегія {s_name}", flush=True)
        for eps in eps_list:
            t0 = time.time()
            for local_i, inst in enumerate(test_instances):
                t_pick = time.time()
                if isinstance(strat, OracleStrategy):
                    m, k = strat.pick_by_index(test_indices_in_oracle[local_i])
                else:
                    m, k = strat.pick(inst)
                pick_time = time.time() - t_pick
                ev = evaluate_pick(inst, m, k, eps, max_iter)
                # Для BayesOpt додатково лічимо власні виклики солвера.
                solver_calls = getattr(strat, "last_solver_calls", 1)
                rows.append(dict(
                    strategy=s_name, eps=eps, instance=local_i,
                    m=m, k=k, **ev,
                    solver_calls=solver_calls,
                    pick_time=pick_time,
                ))
            if verbose:
                print(f"    eps={eps:.0e}  ({time.time()-t0:.1f} с)", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E3: Розподіл (m*, k*)
# ---------------------------------------------------------------------------

def experiment_E3(m_star: np.ndarray, k_star: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(dict(m_star=m_star, k_star=k_star))


# ---------------------------------------------------------------------------
# E4: Теплові карти структури простору рішень
# ---------------------------------------------------------------------------

def experiment_E4(
    instances: Sequence[Instance],
    grids: np.ndarray,           # (N, |m|, |k|)
    n_iter_star: np.ndarray,     # (N,)
    n_examples: int = 3,
) -> Dict[str, np.ndarray]:
    """Обираємо легкий/середній/складний інстанси за квантилями n*
    і повертаємо їх сітки для побудови теплових карт."""
    order = np.argsort(n_iter_star)
    n = len(order)
    picks_idx = [order[n // 4],          # легкий
                 order[n // 2],          # середній
                 order[3 * n // 4]]      # складний
    return dict(
        indices=np.array(picks_idx),
        grids=grids[picks_idx],
        n_iter_star=n_iter_star[picks_idx],
    )


# ---------------------------------------------------------------------------
# E5: Криві збіжності
# ---------------------------------------------------------------------------

def experiment_E5(
    instances: Sequence[Instance],
    indices: Sequence[int],
    strategies: Dict[str, Strategy],
    test_indices_in_oracle: Sequence[int],
    eps: float = 1e-9,
    max_iter: int = 200,
) -> pd.DataFrame:
    """Зібрати rel_err_history для кількох інстансів і всіх стратегій."""
    rows: List[dict] = []
    for s_name, strat in strategies.items():
        for local_i in indices:
            inst = instances[local_i]
            if isinstance(strat, OracleStrategy):
                m, k = strat.pick_by_index(test_indices_in_oracle[local_i])
            else:
                m, k = strat.pick(inst)
            res = solve_mcf(
                inst.A0, inst.A1, inst.A2, inst.A3, m=m, k=k,
                eps=eps, max_iter=max_iter, record_history=True,
            )
            for it, (rel, resd) in enumerate(zip(res.rel_err_history,
                                                 res.residual_history), 1):
                rows.append(dict(
                    strategy=s_name, instance=local_i, iter=it,
                    rel_err=rel, residual=resd,
                ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E6: OOD — повторюємо E2 на OOD-корпусі (виклик зовні).
# ---------------------------------------------------------------------------

# (просто повторне застосування experiment_E2 з ood-інстансами та ood-оракулом)


# ---------------------------------------------------------------------------
# E7: Чутливість до бюджету (для BayesOpt)
# ---------------------------------------------------------------------------

def experiment_E7(
    test_instances: Sequence[Instance],
    n_calls_list: Sequence[int] = (10, 15, 25, 40),
    eps: float = 1e-6,
    max_iter: int = 300,
    seed: int = 0,
    verbose: bool = True,
) -> pd.DataFrame:
    from .strategies import BayesOptStrategy
    rows: List[dict] = []
    for nc in n_calls_list:
        if verbose:
            print(f"  E7: BayesOpt n_calls={nc}", flush=True)
        strat = BayesOptStrategy(n_calls=nc, eps=eps, max_iter=max_iter, seed=seed)
        for i, inst in enumerate(test_instances):
            t0 = time.time()
            m, k = strat.pick(inst)
            ev = evaluate_pick(inst, m, k, eps, max_iter)
            rows.append(dict(
                n_calls=nc, instance=i, m=m, k=k,
                solver_calls=strat.last_solver_calls,
                pick_time=time.time() - t0,
                **ev,
            ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E8: Масштабованість за розміром матриць d
# ---------------------------------------------------------------------------

def experiment_E8(
    d_list: Sequence[int] = (3, 5, 8),
    n_per_d: int = 30,
    eps: float = 1e-6,
    max_iter: int = 300,
    seed: int = 123,
    verbose: bool = True,
) -> pd.DataFrame:
    """Як змінюється вартість вибору (m, k) зі зростанням розміру d.

    Для кожного d генеруємо `n_per_d` випадкових розв'язних інстансів і
    порівнюємо стратегії, що НЕ потребують навченої моделі чи оракула:
        * Original (m=27, k=26) — фіксована пара зі статті;
        * GridSearch / NelderMead / BayesOpt — пошук з бюджетом ~25 викликів.

    Метрики на інстанс: n_iter після вибору, успішність, виклики солвера,
    wall-clock час вибору. Це дає чесну картину масштабованості —
    і якості (n_iter), і ціни (час, виклики).
    """
    from .generator import GenConfig, generate_instance
    from .strategies import (
        OriginalStrategy, GridSearchStrategy,
        NelderMeadStrategy, BayesOptStrategy,
    )

    rows: List[dict] = []
    for d in d_list:
        cfg = GenConfig(d=d)
        rng = np.random.default_rng(seed + d)
        insts: List[Instance] = []
        attempts = 0
        while len(insts) < n_per_d and attempts < n_per_d * 50:
            attempts += 1
            inst = generate_instance(rng, cfg)
            if inst is not None:
                insts.append(inst)
        if verbose:
            print(f"  E8: d={d}  згенеровано {len(insts)} інстансів "
                  f"(спроб={attempts})", flush=True)

        def _make_strategies():
            return {
                "Original": OriginalStrategy(),
                "GridSearch": GridSearchStrategy(n_calls=25, eps=eps,
                                                 max_iter=max_iter),
                "NelderMead": NelderMeadStrategy(start=(10.0, 10.0),
                                                 max_iter_opt=25, eps=eps,
                                                 max_iter=max_iter),
                "BayesOpt": BayesOptStrategy(n_calls=25, eps=eps,
                                             max_iter=max_iter),
            }

        strategies = _make_strategies()
        for s_name, strat in strategies.items():
            for i, inst in enumerate(insts):
                t_pick = time.time()
                m, k = strat.pick(inst)
                pick_time = time.time() - t_pick
                ev = evaluate_pick(inst, m, k, eps, max_iter)
                solver_calls = getattr(strat, "last_solver_calls", 1)
                rows.append(dict(
                    d=d, strategy=s_name, instance=i, m=m, k=k,
                    pick_time=pick_time, solver_calls=solver_calls, **ev,
                ))
    return pd.DataFrame(rows)
