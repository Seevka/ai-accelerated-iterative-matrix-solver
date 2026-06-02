"""Виміряти час одного оракула на кількох інстансах для оцінки бюджету."""
from __future__ import annotations

import time

from mcf_rl.generator import load_corpus
from mcf_rl.oracle import OracleConfig, find_oracle


def main(n: int = 5, path: str = "data/corpus.npz"):
    insts = load_corpus(path)[:n]
    cfg = OracleConfig()
    t0 = time.time()
    for i, inst in enumerate(insts):
        t1 = time.time()
        res = find_oracle(inst, cfg)
        dt = time.time() - t1
        print(f"  #{i+1}: m*={res.m_star:.2f}  k*={res.k_star:.2f}  "
              f"n*={res.n_iter_star}  ({dt:.2f} с)")
    total = time.time() - t0
    print(f"Усього: {total:.1f} с  ({total/n:.2f} с/інстанс)")
    print(f"Прогноз для 2000 (single thread): "
          f"{total/n * 2000 / 60:.1f} хв")


if __name__ == "__main__":
    main()
