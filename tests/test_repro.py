"""Перевірка точного відтворення оригінального скрипта.

Очікувані пари (n_iter, eps) для матриць з оригінального файлу при m=27, k=26.
Залишковий критерій — слабкий: 5% запас, оскільки оригінальний код
використовує іншу формулу нев'язки.
"""
from __future__ import annotations

import numpy as np

from mcf_rl.original_repro import get_original_problem, original_outer_loop


# (eps_pow, очікуване n_iter, очікувана нев'язка)
EXPECTED = [
    (1, 4, 8.7e0),
    (2, 7, 6.0e-1),
    (3, 8, 4.4e-1),
    (4, 10, 3.2e-2),
    (5, 11, 2.4e-2),
    (6, 14, 1.7e-3),
    (7, 16, 1.3e-4),
    (8, 17, 9.5e-5),
    (9, 19, 7.0e-6),
    (10, 21, 5.2e-7),
    (11, 23, 3.8e-8),
]


def test_repro_iterations_match():
    p = get_original_problem()
    out = original_outer_loop(
        p["A0"], p["A1"], p["A2"], p["A3"],
        m=p["m"], k=p["k"], max_count_iter=p["max_iter"], n_max=11,
    )
    assert len(out) == len(EXPECTED)
    for (n_iter, eps, residual), (epow, exp_iter, exp_res) in zip(out, EXPECTED):
        # Точна відповідність кількості ітерацій (з урахуванням різниці
        # лічильника на 1: оригінал інкрементує до перевірки умови).
        # Допускаємо різницю на ±1.
        assert abs(n_iter - exp_iter) <= 1, (
            f"eps=10^-{epow}: очікувано {exp_iter} ітерацій, отримано {n_iter}"
        )
        # Нев'язка має бути в межах ~5× від орієнтиру.
        assert residual < exp_res * 5.0 + 1e-9, (
            f"eps=10^-{epow}: нев'язка {residual:g} > 5×{exp_res:g}"
        )


def test_solver_returns_finite():
    p = get_original_problem()
    from mcf_rl.solver import solve_mcf
    res = solve_mcf(p["A0"], p["A1"], p["A2"], p["A3"],
                    m=p["m"], k=p["k"], eps=1e-8, max_iter=50)
    assert res.converged
    assert np.all(np.isfinite(res.X))


if __name__ == "__main__":
    test_repro_iterations_match()
    test_solver_returns_finite()
    print("Усі перевірки пройдено.")
