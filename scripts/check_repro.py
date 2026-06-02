"""Перевірка: тестова обгортка повторює крок-у-крок числа з оригіналу."""
from __future__ import annotations

from mcf_rl.original_repro import get_original_problem, original_outer_loop


def main():
    p = get_original_problem()
    out = original_outer_loop(
        p["A0"], p["A1"], p["A2"], p["A3"],
        m=p["m"], k=p["k"], max_count_iter=p["max_iter"], n_max=11,
    )
    print("n_iter   eps           нев'язка")
    print("-" * 38)
    for n_iter, eps, residual in out:
        print(f"{n_iter:6d}   {eps:.0e}   {residual:.6e}")


if __name__ == "__main__":
    main()
