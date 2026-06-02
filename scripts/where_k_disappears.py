"""Демонстрація на числах: де саме зникає k.

Показуємо, що:
  - при ітерації 1: P_0 не містить k, тому X_1 однаковий для всіх k.
  - Q_0 містить k, тому Y_1 різний.
  - при ітерації 2: P_1 = (-k*A2*X_1) + Y_1 + (m+1)*A_1.
    Доданок -k*A2*X_1 та доданок (k+1)*A2*X_1 (всередині Y_1)
    взаємно скорочуються — залишається лише A_2*X_1.
    Тому P_1 однаковий для всіх k → X_2 однаковий.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
np.set_printoptions(precision=4, suppress=True)

# Інстанс типу "paperlike"
rng = np.random.default_rng(2024)
_ = rng.standard_normal((3, 3))  # пропускаємо перший виклик, як у proof
_ = rng.standard_normal((3, 3))
_ = rng.standard_normal((3, 3))
A1 = 10.0 * np.eye(3) + 0.5 * rng.standard_normal((3, 3))
A2 = 2.0 * np.eye(3) + 0.3 * rng.standard_normal((3, 3))
A3 = 0.1 * np.eye(3) + 0.05 * rng.standard_normal((3, 3))
A0 = rng.standard_normal((3, 3))

m = 10.0

print("=" * 70)
print("І Т Е Р А Ц І Я   №1   (X_0 = 0, Y_0 = 0)")
print("=" * 70)
for k in [0.0, 26.0, 1000.0]:
    P0 = (m + 1.0) * A1
    Q0 = (k + 1.0) * A2
    X1 = -np.linalg.solve(P0, A0)
    Y1 = Q0 @ X1 - m * A1
    print(f"\n  k = {k}")
    print(f"    P_0 = (m+1)*A_1   ->  ||P_0||_F = {np.linalg.norm(P0):10.4f}   "
          "(не містить k)")
    print(f"    Q_0 = (k+1)*A_2   ->  ||Q_0||_F = {np.linalg.norm(Q0):10.4f}   "
          "(пропорційне (k+1) -> ВЕЛИЧЕЗНА різниця)")
    print(f"    X_1[0,0] = {X1[0, 0]:+.10f}                            "
          "(однакове для всіх k)")
    print(f"    Y_1[0,0] = {Y1[0, 0]:+.10f}                            "
          "(сильно залежить від k)")

print()
print("=" * 70)
print("І Т Е Р А Ц І Я   №2   — ось де відбувається скорочення")
print("=" * 70)
print("Формула:  P_1 = -k*A_2*X_1  +  Y_1  +  (m+1)*A_1")
print("Підставимо Y_1 = (k+1)*A_2*X_1 - m*A_1:")
print("          P_1 = [-k*A_2*X_1] + [(k+1)*A_2*X_1] + [-m*A_1] + [(m+1)*A_1]")
print("              = (-k + k + 1) * A_2*X_1   +   (-m + m + 1) * A_1")
print("              =        1     * A_2*X_1   +        1       * A_1")
print("              = A_2 * X_1 + A_1")
print()
print("Дивимось на ці два доданки ОКРЕМО для різних k:")
print()

for k in [0.0, 26.0, 1000.0]:
    P0 = (m + 1.0) * A1
    Q0 = (k + 1.0) * A2
    X1 = -np.linalg.solve(P0, A0)
    Y1 = Q0 @ X1 - m * A1

    term_a = -k * A2 @ X1                       # внесок з блоку -k*A_2*X
    term_b_full = Y1                            # повний Y_1
    term_b_k_part = (k + 1.0) * A2 @ X1         # частина Y_1 з k
    sum_ab = term_a + term_b_k_part             # коефіцієнт перед A_2*X_1
    A2_X1 = A2 @ X1

    P1 = -k * A2 @ X1 + Y1 + (m + 1.0) * A1
    X2 = -np.linalg.solve(P1, A0)

    print(f"--- k = {k} ---")
    print(f"  доданок  (-k)*A_2*X_1     :  ||·||_F = {np.linalg.norm(term_a):12.4f}")
    print(f"  доданок (k+1)*A_2*X_1     :  ||·||_F = {np.linalg.norm(term_b_k_part):12.4f}")
    print(f"  сума    [(-k)+(k+1)]*A_2*X_1 = 1*A_2*X_1:")
    print(f"           реальна сума    :  ||·||_F = {np.linalg.norm(sum_ab):12.4f}")
    print(f"           A_2*X_1 (еталон) :  ||·||_F = {np.linalg.norm(A2_X1):12.4f}  "
          "<-- ці два числа РІВНІ для всіх k")
    print(f"  P_1 повне                 :  ||P_1||_F = {np.linalg.norm(P1):.6f}  "
          "<-- однакове для всіх k")
    print(f"  X_2 = -P_1^-1 A_0         :  X_2[0,0] = {X2[0, 0]:+.12f}  "
          "<-- однакове для всіх k")
    print()

print("=" * 70)
print("ПІДСУМОК")
print("=" * 70)
print("На ітерації 1: P_0 без k -> X_1 однакове, але Y_1 різне.")
print("На ітерації 2: ДВА k-доданки в P_1 (один з блоку A, другий з Y_1)")
print("              мають коефіцієнти -k та +(k+1). Їхня сума = 1.")
print("              -> k зникає з P_1.")
print("              -> X_2 однакове для всіх k.")
print("Далі індуктивно: всі X_i (i>=2) однакові, всі Y_i різні.")
