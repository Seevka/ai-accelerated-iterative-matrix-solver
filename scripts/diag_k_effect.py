"""Перевірка: чи параметр k РЕАЛЬНО не впливає на схему МГЛД,
у різних режимах (різні розподіли, обумовленість, ініціалізація)."""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from mcf_rl.solver import solve_mcf, build_blocks


def test_one(name: str, A0, A1, A2, A3, m=1.0,
             ks=(-150, -50, 0, 27, 100, 500),
             X0=None):
    print(f"\n--- {name} ---")
    iters, normsX = [], []
    for k in ks:
        r = solve_mcf(A0, A1, A2, A3, m=m, k=float(k),
                      eps=1e-6, max_iter=500, record_history=False, x0=X0)
        nx = float(np.linalg.norm(r.X)) if np.all(np.isfinite(r.X)) else float('nan')
        iters.append(r.n_iter)
        normsX.append(nx)
        print(f"  k={k:>5}: n_iter={r.n_iter:3d}  conv={r.converged}  ||X||={nx:.6f}")
    same_iter = len(set(iters)) == 1
    same_X = max(normsX) - min(normsX) < 1e-10
    print(f"  → {'⚠ ОДНАКОВО' if same_iter and same_X else '✓ k ВПЛИВАЄ'}")
    return same_iter and same_X


def main():
    rng = np.random.default_rng(42)
    d = 3

    # --- Режим A: типовий корпус (як у нас) ---
    A0 = rng.normal(size=(d, d))
    A1 = rng.normal(size=(d, d)); A1 += d * np.eye(d)
    A2 = rng.normal(size=(d, d)); A2 += d * np.eye(d)
    A3 = rng.normal(size=(d, d)); A3 += d * np.eye(d)
    test_one("Типовий випадок (наш корпус)", A0, A1, A2, A3)

    # --- Режим B: матриці 5x5 ---
    d5 = 5
    A0 = rng.normal(size=(d5, d5))
    A1 = rng.normal(size=(d5, d5)) + d5 * np.eye(d5)
    A2 = rng.normal(size=(d5, d5)) + d5 * np.eye(d5)
    A3 = rng.normal(size=(d5, d5)) + d5 * np.eye(d5)
    test_one("Матриці 5×5", A0, A1, A2, A3)

    # --- Режим C: погана обумовленість A_2 (де k теоретично мав би мати вагу) ---
    A0 = rng.normal(size=(d, d))
    A1 = rng.normal(size=(d, d)) + d * np.eye(d)
    # A2 з cond ~ 1e6
    U, _, Vt = np.linalg.svd(rng.normal(size=(d, d)))
    sv = np.array([1.0, 1e-3, 1e-6])
    A2 = U @ np.diag(sv) @ Vt
    A3 = rng.normal(size=(d, d)) + d * np.eye(d)
    test_one("Погано обумовлене A_2 (cond=1e6)", A0, A1, A2, A3)

    # --- Режим D: ненульова ініціалізація X_0 ---
    A0 = rng.normal(size=(d, d))
    A1 = rng.normal(size=(d, d)) + d * np.eye(d)
    A2 = rng.normal(size=(d, d)) + d * np.eye(d)
    A3 = rng.normal(size=(d, d)) + d * np.eye(d)
    X0 = rng.normal(size=(d, d)) * 0.5
    test_one("Ненульове X_0 (rand)", A0, A1, A2, A3, X0=X0)

    # --- Режим E: оригінальний приклад статті 2015 ---
    print("\n--- АЛГЕБРА: подивимось на самі блоки B та структуру M ---")
    A0 = rng.normal(size=(d, d))
    A1 = rng.normal(size=(d, d)) + d * np.eye(d)
    A2 = rng.normal(size=(d, d)) + d * np.eye(d)
    A3 = rng.normal(size=(d, d)) + d * np.eye(d)
    for k in [-50, 0, 50]:
        A, B, C, D = build_blocks(A0, A1, A2, A3, m=1.0, k=k)
        # Для X=Y=0 (стартова ітерація): M = A·0 + B·0 + C = C, тож Z = C^{-1} D
        # Перевіримо чи C^{-1}·D однаковий для різних k
        Z = np.linalg.solve(C, D)
        print(f"  k={k:>4}: ||C||={np.linalg.norm(C):.4f}  ||C^-1·D||={np.linalg.norm(Z):.6f}  "
              f"X_new[0,0]={Z[0,0]:.6f}")

    # Алгебраїчна гіпотеза: блок B має нулі скрізь крім [E,0;0,0],
    # тому при подальших ітераціях вплив k через C компенсується через A.
    print("\n--- Гіпотеза алгебраїчно: ---")
    print("  При X=X*, Y=Y* (нерухома точка) k повинен скоротитися.")
    print("  Перевіряємо: A·kron(I,X*) + B·kron(I,Y*) + C  для різних k")
    A0 = rng.normal(size=(d, d))
    A1 = rng.normal(size=(d, d)) + d * np.eye(d)
    A2 = rng.normal(size=(d, d)) + d * np.eye(d)
    A3 = rng.normal(size=(d, d)) + d * np.eye(d)
    r = solve_mcf(A0, A1, A2, A3, m=1.0, k=0.0, eps=1e-9, max_iter=500)
    Xstar = r.X
    Ystar = Xstar @ Xstar  # Y = X^2 за побудовою
    print(f"  Знайдено X*: ||X||={np.linalg.norm(Xstar):.4f}, n_iter={r.n_iter}")
    for k in [-100, 0, 100]:
        A, B, C, D = build_blocks(A0, A1, A2, A3, m=1.0, k=k)
        kronIX = np.kron(np.eye(2), Xstar)
        kronIY = np.kron(np.eye(2), Ystar)
        M = A @ kronIX + B @ kronIY + C
        Z = np.linalg.solve(M, D)
        Xnew = Z[:d]
        print(f"  k={k:>4}: ||X_new - X*|| = {np.linalg.norm(Xnew - Xstar):.2e}")


if __name__ == "__main__":
    main()
