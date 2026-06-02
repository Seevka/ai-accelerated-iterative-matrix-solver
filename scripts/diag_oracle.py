"""Швидка діагностика: де насправді лежить оптимум k для 20 інстансів?"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from mcf_rl.generator import load_corpus
from mcf_rl.oracle import OracleConfig, find_oracle_batch


def main():
    insts = load_corpus("data/corpus.npz")[:20]
    cfg = OracleConfig(
        grid_m=(-30.0, 50.0, 1.0),
        grid_k=(-150.0, 30.0, 2.0),  # навмисне дуже широко вниз, грубий крок
        refine=True,
    )
    print(f"Сітка m={cfg.grid_m}, k={cfg.grid_k}")
    print(f"Точок на інстанс: ~{((cfg.grid_m[1]-cfg.grid_m[0])/cfg.grid_m[2]+1) * ((cfg.grid_k[1]-cfg.grid_k[0])/cfg.grid_k[2]+1):.0f}")
    res = find_oracle_batch(insts, cfg, n_workers=8, verbose=True)
    ks = np.array([r.k_star for r in res])
    ms = np.array([r.m_star for r in res])
    nstar = np.array([r.n_iter_star for r in res])
    print()
    print(f"=== РЕЗУЛЬТАТИ ===")
    print(f"k*  min={ks.min():.1f}  max={ks.max():.1f}  mean={ks.mean():.1f}  median={np.median(ks):.1f}")
    print(f"m*  min={ms.min():.1f}  max={ms.max():.1f}  mean={ms.mean():.1f}  median={np.median(ms):.1f}")
    print(f"n*  min={nstar.min()}   max={nstar.max()}   mean={nstar.mean():.1f}")
    print()
    print(f"=== РОЗПОДІЛ k* ===")
    bins = [-150, -100, -80, -60, -40, -20, 0, 20, 30]
    for lo, hi in zip(bins[:-1], bins[1:]):
        cnt = ((ks >= lo) & (ks < hi)).sum()
        print(f"  [{lo:>4d}, {hi:>4d}):  {cnt:2d}/20  {'#' * cnt}")
    print()
    n_too_low = (ks < -70).sum()
    n_at_boundary = (ks <= cfg.grid_k[0] + 5).sum()
    if n_at_boundary > 2:
        print(f"⚠ {n_at_boundary}/20 на нижній межі — треба ще ширше")
    elif n_too_low > 5:
        print(f"⚠ {n_too_low}/20 < -70 — нинішня сітка [-80, 30] МОЖЕ упертись")
    else:
        print(f"✓ {n_too_low}/20 < -70 — сітка [-80, 30] має бути ОК")
    print()
    print(f"Деталі (інстанс: m*, k*, n*):")
    for i, (m, k, n) in enumerate(zip(ms, ks, nstar)):
        print(f"  #{i:2d}:  m={m:7.2f}  k={k:7.2f}  n={n}")


if __name__ == "__main__":
    main()
