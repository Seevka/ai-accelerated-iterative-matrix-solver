"""Виділення ознак для політик/сурогатів передбачення (m, k).

З кожної з матриць A_0..A_3 (3×3) виділяємо ~14 базових скалярних дескрипторів:
норма Фробеніуса, max/min сингулярні числа, log10 числа обумовленості,
log10|det|+ε, слід, сума квадратів сингулярних чисел, знак det, дійсні та
уявні частини власних чисел. Додатково додаються відношення норм. У сумі —
близько 60 ознак.
"""
from __future__ import annotations

import numpy as np

from .generator import Instance


def _matrix_features(M: np.ndarray) -> np.ndarray:
    fro = float(np.linalg.norm(M, "fro"))
    try:
        sv = np.linalg.svd(M, compute_uv=False)
    except np.linalg.LinAlgError:
        sv = np.array([0.0, 0.0, 0.0])
    sv_max = float(sv[0])
    sv_min = float(sv[-1])
    cond = sv_max / sv_min if sv_min > 1e-30 else 1e30
    log_cond = float(np.log10(cond + 1e-30))
    det = float(np.linalg.det(M))
    log_abs_det = float(np.log10(abs(det) + 1e-30))
    sign_det = float(np.sign(det))
    tr = float(np.trace(M))
    sum_sv2 = float(np.sum(sv ** 2))

    eigvals = np.linalg.eigvals(M)
    # Сортуємо власні числа за спаданням |·|, щоб ознаки були переставно-стійкі.
    order = np.argsort(-np.abs(eigvals))
    eigvals = eigvals[order]
    eig_re = np.real(eigvals)
    eig_im = np.imag(eigvals)

    feats = [fro, sv_max, sv_min, log_cond, log_abs_det, sign_det, tr, sum_sv2]
    feats.extend(eig_re.tolist())
    feats.extend(eig_im.tolist())
    return np.array(feats, dtype=float)


def extract_features(inst: Instance) -> np.ndarray:
    """Зібрати вектор ознак для одного інстансу."""
    parts = [
        _matrix_features(inst.A0),
        _matrix_features(inst.A1),
        _matrix_features(inst.A2),
        _matrix_features(inst.A3),
    ]
    base = np.concatenate(parts)

    # Додаткові міжматричні відношення (масштаб коефіцієнтів несе сигнал
    # про область припустимих (m, k)).
    fro = [float(np.linalg.norm(M, "fro")) for M in
           (inst.A0, inst.A1, inst.A2, inst.A3)]
    eps = 1e-12
    ratios = np.array([
        fro[0] / (fro[1] + eps),
        fro[1] / (fro[2] + eps),
        fro[2] / (fro[3] + eps),
        fro[0] / (fro[3] + eps),
        np.log10(fro[0] + eps),
        np.log10(fro[1] + eps),
        np.log10(fro[2] + eps),
        np.log10(fro[3] + eps),
    ])

    return np.concatenate([base, ratios])


def feature_dim(d: int = 3) -> int:
    """Повертає кількість ознак (для d=3 — 64)."""
    # 4 матриці × (8 скалярів + 2·d) + 8 відношень
    return 4 * (8 + 2 * d) + 8
