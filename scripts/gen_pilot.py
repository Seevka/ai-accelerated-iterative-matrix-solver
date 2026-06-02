"""Згенерувати малий пілотний корпус (50 інстансів) та зберегти у data/."""
from __future__ import annotations

import os
import time

from mcf_rl.generator import GenConfig, generate_corpus, save_corpus


def main():
    os.makedirs("data", exist_ok=True)
    cfg = GenConfig()
    t0 = time.time()
    insts = generate_corpus(n=50, cfg=cfg, seed=42, verbose=True, n_workers=1)
    print(f"Згенеровано {len(insts)} інстансів за {time.time()-t0:.1f} с.")
    out = "data/pilot_corpus.npz"
    save_corpus(out, insts)
    print(f"Збережено: {out}")


if __name__ == "__main__":
    main()
