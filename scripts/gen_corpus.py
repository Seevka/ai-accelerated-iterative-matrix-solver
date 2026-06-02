"""Згенерувати повний корпус: 2000 in-distribution + 50 out-of-distribution."""
from __future__ import annotations

import os
import time

from mcf_rl.generator import GenConfig, generate_corpus, save_corpus


def main():
    os.makedirs("data", exist_ok=True)

    # --- Основний корпус (in-distribution) ---------------------------------
    cfg = GenConfig()
    t0 = time.time()
    print(f"[ID] Генеруємо 2000 in-distribution інстансів...")
    insts = generate_corpus(n=2000, cfg=cfg, seed=42, verbose=True, n_workers=8)
    print(f"[ID] Готово за {time.time()-t0:.1f} с.")
    save_corpus("data/corpus.npz", insts)
    print(f"[ID] Збережено: data/corpus.npz")

    # --- OOD-корпус: ширший розкид, гірше обумовлені матриці ---------------
    cfg_ood = GenConfig(sigma_X=1.0, sigma_A=2.0, cond_max=1e4)
    t0 = time.time()
    print(f"[OOD] Генеруємо 50 out-of-distribution інстансів...")
    ood = generate_corpus(n=50, cfg=cfg_ood, seed=2025, verbose=True, n_workers=4)
    print(f"[OOD] Готово за {time.time()-t0:.1f} с.")
    save_corpus("data/corpus_ood.npz", ood)
    print(f"[OOD] Збережено: data/corpus_ood.npz")


if __name__ == "__main__":
    main()
