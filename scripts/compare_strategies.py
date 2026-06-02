"""Швидке порівняння наївних/оригінальних/оракульних (m, k) на підмножині."""
from __future__ import annotations

import time

import numpy as np

from mcf_rl.generator import load_corpus
from mcf_rl.oracle import OracleConfig, find_oracle
from mcf_rl.solver import solve_mcf


def run_strategy(insts, m, k, eps=1e-6, max_iter=300):
    iters = []
    fails = 0
    for inst in insts:
        res = solve_mcf(inst.A0, inst.A1, inst.A2, inst.A3,
                        m=m, k=k, eps=eps, max_iter=max_iter,
                        record_history=False)
        if res.converged:
            iters.append(res.n_iter)
        else:
            iters.append(max_iter + 1)
            fails += 1
    return np.array(iters), fails


def main(n: int = 10, path: str = "data/corpus.npz"):
    insts = load_corpus(path)[:n]

    print(f"Порівняння стратегій на n={n} інстансах, eps=1e-6")
    print("=" * 60)

    # --- Наївна "погана" стратегія: фіксована точка біля межі стійкості ----
    naive, f1 = run_strategy(insts, m=1.4, k=1.0)
    print(f"Наївна (m=1.4, k=1.0):  середнє={naive.mean():.1f}  "
          f"медіана={np.median(naive):.0f}  невдач={f1}")

    # --- Стратегія з оригінальної статті ----------------------------------
    orig, f2 = run_strategy(insts, m=27.0, k=26.0)
    print(f"Оригінал (m=27, k=26):  середнє={orig.mean():.1f}  "
          f"медіана={np.median(orig):.0f}  невдач={f2}")

    # --- Оракул ------------------------------------------------------------
    print("\nЗапускаємо оракул...")
    cfg = OracleConfig()
    t0 = time.time()
    oracle_iters = []
    for i, inst in enumerate(insts):
        res = find_oracle(inst, cfg)
        oracle_iters.append(res.n_iter_star)
        print(f"  #{i+1}: m*={res.m_star:.1f}  k*={res.k_star:.1f}  "
              f"n*={res.n_iter_star}", flush=True)
    oracle_iters = np.array(oracle_iters)
    print(f"Оракул:                 середнє={oracle_iters.mean():.1f}  "
          f"медіана={np.median(oracle_iters):.0f}")
    print(f"  (час оракула: {time.time()-t0:.1f} с)")

    print("=" * 60)
    print(f"Економія оракула проти оригіналу: "
          f"{(orig.mean() - oracle_iters.mean()) / orig.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
