"""Навчити сурогатну MLP на (features → m*, k*) з оракульних даних."""
from __future__ import annotations

import os
import time

import numpy as np

from mcf_rl.features import extract_features
from mcf_rl.generator import load_corpus, split_indices
from mcf_rl.oracle import load_oracle
from mcf_rl.surrogate import train_surrogate, save_bundle


def main():
    os.makedirs("models", exist_ok=True)
    print("Завантаження корпусу та оракула...")
    insts = load_corpus("data/corpus.npz")
    oracle = load_oracle("data/oracle.npz")
    assert len(insts) == len(oracle)

    # --- Виділення ознак ---------------------------------------------------
    print("Виділення ознак...")
    t0 = time.time()
    X = np.stack([extract_features(it) for it in insts], axis=0)
    y = np.stack([[r.m_star, r.k_star] for r in oracle], axis=0)
    print(f"  X={X.shape}, y={y.shape}, час={time.time()-t0:.1f} с")

    # --- Розщеплення -------------------------------------------------------
    train_idx, val_idx, test_idx = split_indices(len(insts), seed=0)
    np.savez("data/splits.npz",
             train=train_idx, val=val_idx, test=test_idx)
    print(f"  розщеплення: train={len(train_idx)}  val={len(val_idx)}  "
          f"test={len(test_idx)}")

    # --- Навчання ----------------------------------------------------------
    print("Навчання сурогата...")
    bundle = train_surrogate(
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        epochs=300, batch=64, lr=1e-3, weight_decay=1e-4,
        hidden=(128, 128), seed=0, verbose=True,
    )
    print(f"  найкращий val MSE = {bundle['best_val']:.4f}")

    save_bundle("models/surrogate.pt", bundle)
    print("Збережено: models/surrogate.pt")

    # --- Швидка діагностика на тесті --------------------------------------
    from mcf_rl.surrogate import predict_mk
    pred = predict_mk(bundle, X[test_idx])
    err = pred - y[test_idx]
    print(f"  test MAE: m={np.mean(np.abs(err[:,0])):.2f}  "
          f"k={np.mean(np.abs(err[:,1])):.2f}")


if __name__ == "__main__":
    main()
