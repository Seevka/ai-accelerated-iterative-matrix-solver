"""Запустити повний оракул на основному корпусі та на OOD-корпусі."""
from __future__ import annotations

import os
import time

# Важливо для Windows + numpy/MKL: уникаємо контенції потоків BLAS
# під час multiprocessing. Має бути встановлено ДО імпорту numpy.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from mcf_rl.generator import load_corpus
from mcf_rl.oracle import OracleConfig, find_oracle_batch, save_oracle


def run_one(corpus_path: str, out_path: str, n_workers: int,
             cfg: OracleConfig | None = None):
    insts = load_corpus(corpus_path)
    print(f"\n>>> {corpus_path}: {len(insts)} інстансів, "
          f"{n_workers} процесів")
    cfg = cfg or OracleConfig()
    print(f"     сітка m={cfg.grid_m}, k={cfg.grid_k}")
    t0 = time.time()
    res = find_oracle_batch(insts, cfg, n_workers=n_workers, verbose=True)
    print(f"  Готово за {(time.time()-t0)/60:.1f} хв")
    save_oracle(out_path, res)
    print(f"  Збережено: {out_path}")


def main():
    n_workers = int(os.environ.get("ORACLE_WORKERS", "8"))
    # ID: базова сітка.
    run_one("data/corpus.npz", "data/oracle.npz", n_workers=n_workers)
    # OOD: розширена сітка по m, бо оптимуми можуть бути далі від 0.
    # Діапазон k тримаємо узгодженим з ID-оракулом (реалістичний бенд
    # навколо k=26 зі статті), лише трохи ширшим, щоб уникнути
    # вироджених значень на краю сітки.
    cfg_ood = OracleConfig(
        grid_m=(-60.0, 80.0, 2.0),
        grid_k=(0.0, 50.0, 2.0),
        refine=True,
    )
    run_one("data/corpus_ood.npz", "data/oracle_ood.npz",
            n_workers=max(2, n_workers // 2), cfg=cfg_ood)


if __name__ == "__main__":
    main()
