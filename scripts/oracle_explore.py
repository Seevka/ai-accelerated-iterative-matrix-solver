"""Дослідницький інструмент: вивести оракульну сітку для одного інстансу."""
from __future__ import annotations

import sys

import numpy as np

from mcf_rl.generator import load_corpus
from mcf_rl.oracle import OracleConfig, find_oracle


def main(idx: int = 0, path: str = "data/corpus.npz"):
    insts = load_corpus(path)
    inst = insts[idx]
    cfg = OracleConfig()
    res = find_oracle(inst, cfg)
    print(f"Інстанс #{idx}: m*={res.m_star:.2f}  k*={res.k_star:.2f}  "
          f"n*={res.n_iter_star}  feasible_mk={inst.feasible_mk}")
    print(f"Розмір сітки: {res.grid.shape}, "
          f"min={res.grid.min()}, max={res.grid.max()}")

    best = res.grid.min()
    near = (res.grid <= best + 2)
    print(f"Комірок з n_iter <= n*+2: {near.sum()}")


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    main(idx)
