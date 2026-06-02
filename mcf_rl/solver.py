"""Чисто-функційний рефакторинг ітераційного МГЛД-розв'язувача з оригінального
скрипта `Images/A_3XCubedPlusA_2XSquaredPlusA_1XPlusA_0_to2eqtn2dgMCF_sheme.py`.

Рівняння:
    A_3 X^3 + A_2 X^2 + A_1 X + A_0 = 0,    X, A_i ∈ R^{d×d}.

Зведення до системи двох матричних рівнянь 2-го степеня дає блочні матриці
A, B, C, D розміром (2d)×(2d) та (2d)×d. Одна ітерація:

    M = A · kron(I_2, X) + B · kron(I_2, Y) + C
    Z = M^{-1} · D                       # форма (2d, d)
    X_new = Z[:d, :],   Y_new = Z[d:, :]

Самі блоки залежать від параметрів регуляризації (m, k):

    A = [[-k·A_2,  0],
         [   A_3,  0]]
    B = [[   E,    0],
         [   0,    0]]
    C = [[(m+1)·A_1,    0],
         [(k+1)·A_2,   -E]]
    D = [[      -A_0],
         [      m·A_1]]

Цей модуль експонує одну якісну функцію `solve_mcf`, що повертає повністю
описаний результат `SolveResult`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Структура з результатом
# ---------------------------------------------------------------------------

@dataclass
class SolveResult:
    """Підсумок одного запуску МГЛД-розв'язувача."""

    X: np.ndarray
    """Останнє наближення (d×d). Може містити NaN/Inf, якщо розбіглося."""

    n_iter: int
    """Кількість виконаних ітерацій (>= 1)."""

    converged: bool
    """True, якщо досягнуто заданої відносної точності без розбіжності."""

    final_residual: float
    """||A_3 X^3 + A_2 X^2 + A_1 X + A_0||_F на останньому наближенні."""

    residual_history: List[float] = field(default_factory=list)
    """Норма нев'язки рівняння на кожній ітерації."""

    rel_err_history: List[float] = field(default_factory=list)
    """Відносний крок ||X_i - X_{i-1}||_F / ||X_i||_F на кожній ітерації."""

    diverged: bool = False
    """True, якщо спрацював захист від розбіжності (NaN/Inf або переповнення)."""

    failure_reason: Optional[str] = None
    """Один з варіантів: None, 'singular', 'inv_error', 'nan_inf',
    'overflow', 'max_iter'."""


# ---------------------------------------------------------------------------
# Побудова блочних матриць
# ---------------------------------------------------------------------------

def build_blocks(
    A0: np.ndarray,
    A1: np.ndarray,
    A2: np.ndarray,
    A3: np.ndarray,
    m: float,
    k: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Побудувати блоки A, B, C розміром (2d)×(2d) та D розміром (2d)×d
    для заданих параметрів (m, k). Повторює побудову з оригінального скрипта.
    """
    d = A0.shape[0]
    E = np.eye(d)
    Z = np.zeros((d, d))

    A = np.block([[-k * A2,  Z],
                  [    A3,   Z]])
    B = np.block([[      E,  Z],
                  [      Z,  Z]])
    C = np.block([[(m + 1.0) * A1,  Z],
                  [(k + 1.0) * A2, -E]])
    D = np.vstack([-A0, m * A1])
    return A, B, C, D


def equation_residual(
    X: np.ndarray, A0: np.ndarray, A1: np.ndarray, A2: np.ndarray, A3: np.ndarray
) -> float:
    """Обчислити ||A_3 X^3 + A_2 X^2 + A_1 X + A_0||_F."""
    R = A3 @ np.linalg.matrix_power(X, 3) + A2 @ X @ X + A1 @ X + A0
    return float(np.linalg.norm(R, "fro"))


# ---------------------------------------------------------------------------
# Основний розв'язувач
# ---------------------------------------------------------------------------

def solve_mcf(
    A0: np.ndarray,
    A1: np.ndarray,
    A2: np.ndarray,
    A3: np.ndarray,
    m: float,
    k: float,
    *,
    eps: float = 1e-6,
    max_iter: int = 200,
    x0: Optional[np.ndarray] = None,
    y0: Optional[np.ndarray] = None,
    overflow_thresh: float = 1e15,
    cond_thresh: float = 1e14,
    record_history: bool = True,
) -> SolveResult:
    """Запуск МГЛД-схеми до відносної точності `eps`.

    Параметри
    ---------
    A0..A3 : ndarray (d, d)
        Коефіцієнти рівняння.
    m, k : float
        Параметри регуляризації, що керують швидкістю збіжності.
    eps : float
        Цільова відносна точність кроку ||X - X_prev||_F / ||X||_F.
    max_iter : int
        Максимум ітерацій до оголошення про незбіжність.
    x0, y0 : ndarray (d, d), необов'язкові
        Початкові наближення. За замовчуванням — нульові матриці
        (як у оригіналі).
    overflow_thresh : float
        Якщо ||X||_F перевищує — вважаємо розбіжністю.
    cond_thresh : float
        Якщо число обумовленості перевищує — обернення нестійке.
    record_history : bool
        Якщо False, історія нев'язки/похибок не зберігається (швидше).
    """
    d = A0.shape[0]
    if x0 is None:
        X = np.zeros((d, d))
    else:
        X = x0.astype(float).copy()
    if y0 is None:
        Y = np.zeros((d, d))
    else:
        Y = y0.astype(float).copy()

    A, B, C, D = build_blocks(A0, A1, A2, A3, m, k)

    res_hist: List[float] = []
    err_hist: List[float] = []

    X_prev = X.copy()
    converged = False
    diverged = False
    reason: Optional[str] = None
    last_residual = float("nan")

    for it in range(1, max_iter + 1):
        # --- Будуємо M = A·kron(I_2, X) + B·kron(I_2, Y) + C ----------------
        # kron(I_2, X) — це блочно-діагональна матриця diag(X, X). Множення
        # A справа на неї дає [[A11·X, A12·X], [A21·X, A22·X]], що повністю
        # відповідає явній побудові з оригіналу.
        kron_X = np.block([[X, np.zeros_like(X)],
                           [np.zeros_like(X), X]])
        kron_Y = np.block([[Y, np.zeros_like(Y)],
                           [np.zeros_like(Y), Y]])
        M = A @ kron_X + B @ kron_Y + C

        # --- Стійке обернення через перевірку обумовленості (SVD) -----------
        try:
            sv = np.linalg.svd(M, compute_uv=False)
        except np.linalg.LinAlgError:
            reason = "inv_error"
            diverged = True
            break
        if sv[-1] <= 0.0 or sv[0] / sv[-1] > cond_thresh:
            reason = "singular"
            diverged = True
            break
        try:
            M_inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            reason = "inv_error"
            diverged = True
            break

        Z = M_inv @ D
        X_new = Z[:d, :]
        Y_new = Z[d:, :]

        if not np.all(np.isfinite(X_new)) or not np.all(np.isfinite(Y_new)):
            reason = "nan_inf"
            diverged = True
            break

        x_norm = float(np.linalg.norm(X_new, "fro"))
        if x_norm > overflow_thresh:
            reason = "overflow"
            diverged = True
            X = X_new
            Y = Y_new
            break

        diff = float(np.linalg.norm(X_new - X_prev, "fro"))
        rel_err = diff / x_norm if x_norm > 1e-30 else diff

        X_prev = X_new
        X = X_new
        Y = Y_new

        if record_history:
            last_residual = equation_residual(X, A0, A1, A2, A3)
            res_hist.append(last_residual)
            err_hist.append(rel_err)

        if rel_err < eps and it > 1:
            converged = True
            break

    if not converged and not diverged and reason is None:
        reason = "max_iter"

    if not record_history or not np.isfinite(last_residual):
        last_residual = equation_residual(X, A0, A1, A2, A3) if np.all(
            np.isfinite(X)
        ) else float("inf")

    # Лічильник ітерацій повертаємо як в оригінальному скрипті (it+1):
    # там `i` інкрементувалося ДО перевірки умови, тож фінальне значення
    # на 1 більше за кількість виконаних тіл циклу.
    return SolveResult(
        X=X,
        n_iter=it + 1,
        converged=converged,
        final_residual=last_residual,
        residual_history=res_hist,
        rel_err_history=err_hist,
        diverged=diverged,
        failure_reason=reason,
    )
