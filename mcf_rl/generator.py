"""Генератор випадкових рівнянь з відомим коренем.

Стратегія (обернена задача):
    1. Генеруємо цільовий корінь X* (мала норма Фробеніуса).
    2. Генеруємо A_3, A_2, A_1 з контролем числа обумовленості.
    3. Обчислюємо A_0 = -(A_3 X*^3 + A_2 X*^2 + A_1 X*), щоб X* був точним
       коренем (з точністю до плаваючої коми).
    4. Приймаємо лише ті рівняння, які `solve_mcf` може розв'язати хоча б
       при одній точці (m, k) з невеликої сітки.

Корпус зберігається у одному .npz-файлі з вкладеними масивами.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .solver import solve_mcf


@dataclass
class GenConfig:
    d: int = 3
    """Розмірність матриць."""

    sigma_X: float = 0.5
    """Стандартне відхилення елементів цільового кореня X*."""

    sigma_A: float = 1.0
    """Стандартне відхилення елементів A_1, A_2, A_3."""

    cond_max: float = 1e3
    """Відкидати, якщо число обумовленості перевищує (необхідна оборотність)."""

    feasibility_grid: Tuple[Tuple[float, float], ...] = (
        (1.4, 1.0), (10.0, 10.0), (27.0, 26.0), (15.0, 15.0), (5.0, 5.0),
        (30.0, 30.0), (40.0, 30.0), (8.0, 12.0),
    )
    """Кілька пробних (m, k); рівняння приймається, якщо хоч одна збігається."""

    feasibility_eps: float = 1e-6
    """Точність для перевірки придатності."""

    feasibility_max_iter: int = 300
    """Ліміт ітерацій для перевірки придатності."""

    max_attempts_per_sample: int = 50
    """Скільки відкидань підряд дозволено на один інстанс."""


@dataclass
class Instance:
    A0: np.ndarray
    A1: np.ndarray
    A2: np.ndarray
    A3: np.ndarray
    X_star: np.ndarray
    feasible_mk: Tuple[float, float]
    """Пара (m, k), що збіглася — підтверджує, що інстанс розв'язний."""


def _sample_well_conditioned(
    rng: np.random.Generator, d: int, sigma: float, cond_max: float
) -> np.ndarray:
    for _ in range(50):
        M = rng.normal(0.0, sigma, size=(d, d))
        try:
            sv = np.linalg.svd(M, compute_uv=False)
        except np.linalg.LinAlgError:
            continue
        if sv[-1] > 0 and sv[0] / sv[-1] <= cond_max:
            return M
    return M  # запасний варіант — повертаємо останній зразок


def generate_instance(
    rng: np.random.Generator, cfg: GenConfig
) -> Optional[Instance]:
    """Генерує один придатний інстанс або None, якщо не вдалося."""
    d = cfg.d
    for _ in range(cfg.max_attempts_per_sample):
        X = rng.normal(0.0, cfg.sigma_X, size=(d, d))
        A1 = _sample_well_conditioned(rng, d, cfg.sigma_A, cfg.cond_max)
        A2 = _sample_well_conditioned(rng, d, cfg.sigma_A, cfg.cond_max)
        A3 = _sample_well_conditioned(rng, d, cfg.sigma_A, cfg.cond_max)

        X2 = X @ X
        X3 = X2 @ X
        A0 = -(A3 @ X3 + A2 @ X2 + A1 @ X)

        # Придатність: знайти НАЙКРАЩУ (m, k) з пробних, що дає збіжність.
        # Гарантує, що рівняння справді розв'язне до заданої точності,
        # а не лише ледь-ледь придатне.
        best_mk: Optional[Tuple[float, float]] = None
        best_iter = 10 ** 9
        for (m, k) in cfg.feasibility_grid:
            res = solve_mcf(
                A0, A1, A2, A3, m=m, k=k,
                eps=cfg.feasibility_eps,
                max_iter=cfg.feasibility_max_iter,
                record_history=False,
            )
            if res.converged and np.all(np.isfinite(res.X)):
                if res.n_iter < best_iter:
                    best_iter = res.n_iter
                    best_mk = (m, k)
        if best_mk is not None:
            return Instance(
                A0=A0, A1=A1, A2=A2, A3=A3, X_star=X,
                feasible_mk=best_mk,
            )
    return None


def _gen_worker(args):
    seed_seq, cfg = args
    rng = np.random.default_rng(seed_seq)
    return generate_instance(rng, cfg)


def generate_corpus(
    n: int,
    cfg: Optional[GenConfig] = None,
    seed: int = 42,
    verbose: bool = True,
    n_workers: int = 1,
) -> List[Instance]:
    cfg = cfg or GenConfig()
    if n_workers <= 1:
        rng = np.random.default_rng(seed)
        out: List[Instance] = []
        rejects = 0
        while len(out) < n:
            inst = generate_instance(rng, cfg)
            if inst is None:
                rejects += 1
                continue
            out.append(inst)
            if verbose and len(out) % max(1, n // 20) == 0:
                print(f"  згенеровано {len(out)}/{n}  (відкинуто={rejects})",
                      flush=True)
        if verbose:
            print(f"Готово: {len(out)} інстансів, {rejects} відкинуто.")
        return out

    # Паралельна гілка: кожен робітник отримує незалежний потік випадкових
    # чисел від єдиного майстер-зерна.
    from multiprocessing import Pool
    master = np.random.SeedSequence(seed)
    out_par: List[Instance] = []
    rejects = 0
    with Pool(processes=n_workers) as pool:
        # Подаємо великі пачки seed-послідовностей наперед.
        batch_size = max(n_workers * 8, n)
        while len(out_par) < n:
            seeds = master.spawn(batch_size)
            args = [(s, cfg) for s in seeds]
            for inst in pool.imap_unordered(_gen_worker, args, chunksize=4):
                if len(out_par) >= n:
                    break
                if inst is None:
                    rejects += 1
                    continue
                out_par.append(inst)
                if verbose and len(out_par) % max(1, n // 20) == 0:
                    print(f"  згенеровано {len(out_par)}/{n}  "
                          f"(відкинуто={rejects})", flush=True)
    if verbose:
        print(f"Готово: {len(out_par)} інстансів, {rejects} відкинуто.")
    return out_par[:n]


def save_corpus(path: str, instances: List[Instance]) -> None:
    """Зберегти корпус у стиснутий .npz."""
    arr = lambda key: np.stack([getattr(it, key) for it in instances], axis=0)
    np.savez_compressed(
        path,
        A0=arr("A0"), A1=arr("A1"), A2=arr("A2"), A3=arr("A3"),
        X_star=arr("X_star"),
        feasible_mk=np.array([it.feasible_mk for it in instances], dtype=float),
    )


def load_corpus(path: str) -> List[Instance]:
    """Завантажити корпус зі стиснутого .npz."""
    data = np.load(path)
    n = data["A0"].shape[0]
    return [
        Instance(
            A0=data["A0"][i], A1=data["A1"][i], A2=data["A2"][i],
            A3=data["A3"][i], X_star=data["X_star"][i],
            feasible_mk=tuple(data["feasible_mk"][i]),
        )
        for i in range(n)
    ]


def split_indices(
    n: int, ratios=(0.7, 0.15, 0.15), seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Випадково розділити індекси на (train, val, test) за заданими частками."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    return (perm[:n_train],
            perm[n_train:n_train + n_val],
            perm[n_train + n_val:])
