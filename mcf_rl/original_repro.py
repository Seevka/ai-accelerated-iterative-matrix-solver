"""Обгортка для відтворення результатів оригінального скрипта.

Оригінальний скрипт перезапускає X = Y = 0 для кожної цільової точності
n = 1..11 та виводить (iters, eps = 10^-n, residual). Тут ми точно
відтворюємо цю поведінку поверх рефакторованого `solve_mcf`, щоб мати
змогу перевірити збіг кількості ітерацій байт-у-байт.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .solver import solve_mcf


def original_outer_loop(
    A0: np.ndarray,
    A1: np.ndarray,
    A2: np.ndarray,
    A3: np.ndarray,
    m: float,
    k: float,
    max_count_iter: int = 37,
    n_max: int = 11,
) -> List[Tuple[int, float, float]]:
    """Повторити прохід по точностях з оригіналу.
    Повертає список (n_iter, eps, residual) для n = 1..n_max.
    """
    out: List[Tuple[int, float, float]] = []
    for n in range(1, n_max + 1):
        eps = 10 ** (-n)
        res = solve_mcf(
            A0, A1, A2, A3, m=m, k=k,
            eps=eps, max_iter=max_count_iter,
            record_history=False,
        )
        out.append((res.n_iter, eps, res.final_residual))
    return out


def get_original_problem() -> dict:
    """Повертає матриці та параметри (m, k, max_iter) точно як в оригінальному
    скрипті."""
    A_1 = np.array([[-12.0, 11, -13], [-16, 0.7, -3], [12, 13, 11.0]])
    A_2 = np.array([[9, -1.0, 3], [12, -4, 3], [20.2, 0.3, -0.01]])
    A_3 = np.array([[-9, 1.0, 3], [2.0, 4, 3], [0.2, 0.3, -1]])
    A_0 = np.array([[-1.0, 1.1, -1.3], [-3.6, 0.7, -3], [1.2, 1.3, 11.0]])
    return dict(A0=A_0, A1=A_1, A2=A_2, A3=A_3, m=27.0, k=26.0, max_iter=37)
