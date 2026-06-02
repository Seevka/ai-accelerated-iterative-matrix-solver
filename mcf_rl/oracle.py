"""Оракул: референсні (m*, k*) для кожного інстансу через щільну сітку
плюс локальне уточнення Нелдера-Міда.

Модель витрат
-------------
Для кожного інстансу обчислюємо `solve_mcf` на грубій сітці у площині (m, k),
вибираємо точку з мінімальною кількістю ітерацій (з штрафом за розбіжність),
далі — Нелдер-Мід локально. Тривіально паралелізується по інстансах.

Вихід (на один інстанс)
-----------------------
    m_star: float
    k_star: float
    n_iter_star: int        # найкраще знайдене n_iter при (m*, k*) для заданого eps
    grid: 2D ndarray        # n_iter на сітці (для теплових мап)
    grid_m: 1D ndarray
    grid_k: 1D ndarray
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .generator import Instance
from .solver import solve_mcf


@dataclass
class OracleConfig:
    eps: float = 1e-6
    """Цільова точність для метрики кількості ітерацій."""

    max_iter: int = 300
    """Ліміт ітерацій (також штраф за розбіжність)."""

    grid_m: Tuple[float, float, float] = (-30.0, 50.0, 1.0)
    """(старт, кінець включно, крок) для сітки m."""

    grid_k: Tuple[float, float, float] = (10.0, 40.0, 1.0)
    """(старт, кінець включно, крок) для сітки k.
    Реалістичний діапазон навколо значення з оригінальної статті (k=26)."""

    refine: bool = True
    """Якщо True — запустити Нелдера-Міда від найкращої точки сітки."""

    # Цільова функція цілочислова (n_iter), тому fatol=0 — приймаємо лише
    # СТРОГЕ покращення; xatol=0.5 дає крок на пів-комірки сітки, що
    # дозволяє НМ дослідити сусідні (m, k) і реально вдосконалити оптимум.
    refine_xatol: float = 0.5
    refine_fatol: float = 0.0
    refine_maxiter: int = 60

    centroid_tol: float = 0.0
    """Якщо > 0, повертати центроїд комірок з n_iter <= n* + centroid_tol·n*
    замість єдиного argmin. Корисно, коли оптимум — широке плато."""


@dataclass
class OracleResult:
    m_star: float
    k_star: float
    n_iter_star: int
    grid: np.ndarray
    grid_m: np.ndarray
    grid_k: np.ndarray


def _score(
    inst: Instance, m: float, k: float, eps: float, max_iter: int
) -> int:
    """Оцінка точки: n_iter при збіжності, або (max_iter + 1) як штраф."""
    res = solve_mcf(
        inst.A0, inst.A1, inst.A2, inst.A3, m=m, k=k,
        eps=eps, max_iter=max_iter, record_history=False,
    )
    if res.converged:
        return res.n_iter
    return max_iter + 1


def evaluate_grid(
    inst: Instance, cfg: OracleConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Обчислити n_iter на повній сітці (m, k)."""
    m_arr = np.arange(cfg.grid_m[0], cfg.grid_m[1] + 1e-9, cfg.grid_m[2])
    k_arr = np.arange(cfg.grid_k[0], cfg.grid_k[1] + 1e-9, cfg.grid_k[2])
    grid = np.empty((len(m_arr), len(k_arr)), dtype=np.int32)
    for i, m in enumerate(m_arr):
        for j, k in enumerate(k_arr):
            grid[i, j] = _score(inst, float(m), float(k), cfg.eps, cfg.max_iter)
    return grid, m_arr, k_arr


def find_oracle(inst: Instance, cfg: OracleConfig) -> OracleResult:
    """Знайти оптимальні (m*, k*) для одного інстансу."""
    grid, m_arr, k_arr = evaluate_grid(inst, cfg)
    i, j = np.unravel_index(np.argmin(grid), grid.shape)
    m0, k0 = float(m_arr[i]), float(k_arr[j])
    best_score = int(grid[i, j])

    if cfg.refine and best_score <= cfg.max_iter:
        # Нелдер-Мід на цілочисловій цільовій функції з box-обмеженнями.
        def f(x):
            m, k = float(x[0]), float(x[1])
            if not (m_arr[0] - 0.5 <= m <= m_arr[-1] + 0.5):
                return cfg.max_iter + 100
            if not (k_arr[0] - 0.5 <= k <= k_arr[-1] + 0.5):
                return cfg.max_iter + 100
            return _score(inst, m, k, cfg.eps, cfg.max_iter)

        res = minimize(
            f, x0=np.array([m0, k0]), method="Nelder-Mead",
            options=dict(
                xatol=cfg.refine_xatol, fatol=cfg.refine_fatol,
                maxiter=cfg.refine_maxiter, adaptive=True,
            ),
        )
        if int(res.fun) < best_score:
            m0, k0 = float(res.x[0]), float(res.x[1])
            best_score = int(res.fun)

    # Опційно: замінити (m0, k0) на центроїд області майже-оптимуму.
    # Корисно як ціль для регресії, оскільки оптимум зазвичай — широке плато.
    if cfg.centroid_tol > 0.0 and best_score <= cfg.max_iter:
        threshold = best_score * (1.0 + cfg.centroid_tol)
        mask = grid <= threshold
        if mask.any():
            ii, jj = np.where(mask)
            m0 = float(m_arr[ii].mean())
            k0 = float(k_arr[jj].mean())

    return OracleResult(
        m_star=m0, k_star=k0, n_iter_star=best_score,
        grid=grid, grid_m=m_arr, grid_k=k_arr,
    )


# ---------------------------------------------------------------------------
# Паралельний пакетний оракул
# ---------------------------------------------------------------------------

def _worker(args):
    idx, inst, cfg = args
    res = find_oracle(inst, cfg)
    return idx, res


def find_oracle_batch(
    instances: Sequence[Instance],
    cfg: OracleConfig,
    n_workers: int = 1,
    verbose: bool = True,
) -> List[OracleResult]:
    """Запустити оракул на множині інстансів (опційно — паралельно)."""
    out: List[OracleResult] = [None] * len(instances)  # type: ignore
    if n_workers <= 1:
        for idx, inst in enumerate(instances):
            out[idx] = find_oracle(inst, cfg)
            if verbose and (idx + 1) % max(1, len(instances) // 50) == 0:
                print(f"  оракул {idx+1}/{len(instances)}", flush=True)
        return out

    from multiprocessing import Pool
    work = [(i, inst, cfg) for i, inst in enumerate(instances)]
    with Pool(processes=n_workers) as pool:
        for done, (idx, res) in enumerate(
            pool.imap_unordered(_worker, work, chunksize=1), 1
        ):
            out[idx] = res
            if verbose and (done % max(1, len(instances) // 50) == 0
                            or done == len(instances)):
                print(f"  оракул {done}/{len(instances)}", flush=True)
    return out


def save_oracle(path: str, results: Sequence[OracleResult]) -> None:
    np.savez_compressed(
        path,
        m_star=np.array([r.m_star for r in results], dtype=float),
        k_star=np.array([r.k_star for r in results], dtype=float),
        n_iter_star=np.array([r.n_iter_star for r in results], dtype=np.int32),
        grids=np.stack([r.grid for r in results], axis=0),
        grid_m=results[0].grid_m,
        grid_k=results[0].grid_k,
    )


def load_oracle(path: str) -> List[OracleResult]:
    d = np.load(path)
    n = d["m_star"].shape[0]
    return [
        OracleResult(
            m_star=float(d["m_star"][i]),
            k_star=float(d["k_star"][i]),
            n_iter_star=int(d["n_iter_star"][i]),
            grid=d["grids"][i],
            grid_m=d["grid_m"],
            grid_k=d["grid_k"],
        )
        for i in range(n)
    ]
