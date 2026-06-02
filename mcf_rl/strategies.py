"""Стратегії вибору параметрів (m, k) — єдиний інтерфейс для бенчмарку.

Кожна стратегія реалізує клас з методом
    pick(inst: Instance) -> tuple[float, float]
і опціонально `name` (для звітів). Деякі стратегії потребують підготовки
(`fit`/завантаження артефактів).

Стратегії
---------
S1  Naive            — фіксована "погана" пара з межі стійкості
S2  Original         — точно з оригінальної статті (m=27, k=26)
S3  SurrogateMLP     — MLP, навчений на (features → m*, k*)
S4  EnsembleClassif  — байєс-ансамбль grid-класифікаторів (kNN+RF+GBM)
S5  BayesOpt         — байєсівська оптимізація з лімітом викликів
S6  RL_SAC           — політика, навчена через SAC у MatrixMCFEnv
S7  Oracle           — оракул (референсні m*, k* з оракульного файлу)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .features import extract_features
from .generator import Instance
from .solver import solve_mcf


# ---------------------------------------------------------------------------
# Базовий протокол
# ---------------------------------------------------------------------------

class Strategy:
    name: str = "base"

    def pick(self, inst: Instance) -> Tuple[float, float]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# S1, S2 — фіксовані стратегії
# ---------------------------------------------------------------------------

class NaiveStrategy(Strategy):
    """Свідомо неоптимальні (m, k) з межі стійкості — для контрасту.
    Значення (m=1.4, k=1.0) — буквально закоментована альтернатива з
    оригінального скрипта Недашковського (`# m = 1.40; k = 1.0`)."""
    name = "Naive"

    def __init__(self, m: float = 1.4, k: float = 1.0):
        self.m = m
        self.k = k

    def pick(self, inst: Instance) -> Tuple[float, float]:
        return self.m, self.k


class OriginalStrategy(Strategy):
    """Параметри з оригінальної статті Недашковського."""
    name = "Original"

    def __init__(self, m: float = 27.0, k: float = 26.0):
        self.m = m
        self.k = k

    def pick(self, inst: Instance) -> Tuple[float, float]:
        return self.m, self.k


# ---------------------------------------------------------------------------
# S3 — MLP-сурогат
# ---------------------------------------------------------------------------

class SurrogateStrategy(Strategy):
    """MLP, що передбачає (m, k) за ознаками інстансу."""
    name = "SurrogateMLP"

    def __init__(self, bundle: dict):
        self.bundle = bundle

    def pick(self, inst: Instance) -> Tuple[float, float]:
        from .surrogate import predict_mk
        feats = extract_features(inst).reshape(1, -1)
        mk = predict_mk(self.bundle, feats)[0]
        return float(mk[0]), float(mk[1])


# ---------------------------------------------------------------------------
# S4 — Класифікаторний ансамбль (baseline)
# ---------------------------------------------------------------------------

class ClassifierEnsembleStrategy(Strategy):
    """Дискретизує (m, k) у комірки сітки, навчає кілька класифікаторів
    (kNN, RandomForest, GBM) і голосує. Базовий "не-нейромережевий" baseline.
    """
    name = "EnsembleClassif"

    def __init__(self, models, x_std, m_grid: np.ndarray, k_grid: np.ndarray,
                 n_classes: int):
        self.models = models
        self.x_std = x_std
        self.m_grid = m_grid
        self.k_grid = k_grid
        self.n_classes = int(n_classes)

    @classmethod
    def fit(
        cls,
        X: np.ndarray, m_star: np.ndarray, k_star: np.ndarray,
        m_bins: int = 8, k_bins: int = 8,
    ) -> "ClassifierEnsembleStrategy":
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler

        # Дискретизуємо цілі у бункети — спільний multi-class label.
        # Якщо квантилі дають повторювані межі (через дискретну сітку оракула
        # m*/k* часто збігаються), беремо унікальні значення і відповідно
        # зменшуємо фактичну кількість бункетів, щоб уникнути порожніх класів.
        m_edges = np.unique(np.quantile(m_star, np.linspace(0, 1, m_bins + 1)))
        k_edges = np.unique(np.quantile(k_star, np.linspace(0, 1, k_bins + 1)))
        m_bins = max(1, len(m_edges) - 1)
        k_bins = max(1, len(k_edges) - 1)
        m_idx = np.clip(np.digitize(m_star, m_edges[1:-1]), 0, m_bins - 1)
        k_idx = np.clip(np.digitize(k_star, k_edges[1:-1]), 0, k_bins - 1)
        labels = m_idx * k_bins + k_idx

        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)

        models = [
            KNeighborsClassifier(n_neighbors=10),
            RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
            GradientBoostingClassifier(n_estimators=100, random_state=0),
        ]
        for m in models:
            m.fit(Xs, labels)

        # Збережемо центри бункетів як цільові значення.
        m_centers = 0.5 * (m_edges[:-1] + m_edges[1:])
        k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
        return cls(
            models=(models, k_bins),
            x_std=scaler,
            m_grid=m_centers, k_grid=k_centers,
            n_classes=m_bins * k_bins,
        )

    def pick(self, inst: Instance) -> Tuple[float, float]:
        models, k_bins = self.models
        feats = extract_features(inst).reshape(1, -1)
        Xs = self.x_std.transform(feats)
        # Усереднюємо ймовірності класів між моделями (soft voting).
        # Кожна модель може мати власний підмножинний classes_, тому
        # вирівнюємо у спільний простір [0, n_total_classes).
        n_total = self.n_classes
        agg = np.zeros(n_total, dtype=float)
        for m in models:
            p = m.predict_proba(Xs)[0]
            classes = np.asarray(m.classes_, dtype=int)
            agg[classes] += p
        agg /= len(models)
        cls_idx = int(np.argmax(agg))
        m_idx, k_idx = divmod(cls_idx, k_bins)
        m_idx = int(np.clip(m_idx, 0, len(self.m_grid) - 1))
        k_idx = int(np.clip(k_idx, 0, len(self.k_grid) - 1))
        return float(self.m_grid[m_idx]), float(self.k_grid[k_idx])


# ---------------------------------------------------------------------------
# S5 — Байєсівська оптимізація (для одного інстансу, бюджет викликів)
# ---------------------------------------------------------------------------

class BayesOptStrategy(Strategy):
    """Для кожного інстансу запускає skopt.gp_minimize з лімітом n_calls.
    Це чесний baseline "розумного, але без навчання" пошуку.
    """
    name = "BayesOpt"

    def __init__(
        self,
        bounds: Tuple[Tuple[float, float], Tuple[float, float]] = (
            (-30.0, 50.0), (-30.0, 50.0)
        ),
        n_calls: int = 25,
        n_initial: int = 8,
        eps: float = 1e-6,
        max_iter: int = 300,
        seed: int = 0,
    ):
        self.bounds = bounds
        self.n_calls = n_calls
        self.n_initial = n_initial
        self.eps = eps
        self.max_iter = max_iter
        self.seed = seed
        # Зберігаємо кеш викликів солвера, які знадобляться при оцінці.
        # (BO робить власний пошук — лічильник викликів солвера повертається
        # окремо через `last_solver_calls`.)
        self.last_solver_calls = 0

    def pick(self, inst: Instance) -> Tuple[float, float]:
        from skopt import gp_minimize
        from skopt.space import Real

        space = [Real(*self.bounds[0], name="m"),
                 Real(*self.bounds[1], name="k")]
        calls = {"n": 0}

        def objective(x):
            m, k = float(x[0]), float(x[1])
            calls["n"] += 1
            res = solve_mcf(
                inst.A0, inst.A1, inst.A2, inst.A3, m=m, k=k,
                eps=self.eps, max_iter=self.max_iter, record_history=False,
            )
            if res.converged:
                return float(res.n_iter)
            return float(self.max_iter + 100)

        result = gp_minimize(
            objective, space,
            n_calls=self.n_calls,
            n_initial_points=self.n_initial,
            random_state=self.seed,
            acq_func="EI",
        )
        self.last_solver_calls = calls["n"]
        return float(result.x[0]), float(result.x[1])


# ---------------------------------------------------------------------------
# S6 — RL-політика (SAC)
# ---------------------------------------------------------------------------

class RLStrategy(Strategy):
    """Викликає навчену SAC-політику через ПОВНИЙ роллаут у MatrixMCFEnv:
    середовище керує (m, k) покроково (як під час навчання), а pick()
    повертає фінальну пару (m, k), на якій епізод завершився
    (збіжність / розбіжність / max_steps).

    Це чесніше за zero-shot варіант: інакше SAC змушений був би видавати
    оптимальні (m, k) за один крок із середини області, що не відповідає
    режиму його навчання.
    """
    name = "RL_SAC"

    def __init__(self, model, x_std, env_cfg=None):
        self.model = model
        self.x_std = x_std
        self.env_cfg = env_cfg

    def pick(self, inst: Instance) -> Tuple[float, float]:
        # Локальний імпорт, щоб не тягнути gymnasium при вимкненому RL.
        from .env import MatrixMCFEnv, EnvConfig
        cfg = self.env_cfg or EnvConfig()
        env = MatrixMCFEnv([inst], self.x_std, cfg, seed=0)
        obs, _ = env.reset(options={"index": 0})
        last_m, last_k = float(cfg.init_m), float(cfg.init_k)
        for _ in range(cfg.max_env_steps):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _r, terminated, truncated, info = env.step(action)
            last_m = float(info.get("m", last_m))
            last_k = float(info.get("k", last_k))
            if terminated or truncated:
                break
        return last_m, last_k


def _make_initial_obs(feats_n: np.ndarray, history_len: int = 4) -> np.ndarray:
    """(Залишено для зворотної сумісності.) Початкова обсервація для RL:
    ознаки + нульова історія + (m_norm, k_norm) = (0, 0) + progress=0."""
    return np.concatenate([
        feats_n.astype(np.float32),
        np.zeros(history_len, dtype=np.float32),
        np.zeros(2, dtype=np.float32),
        np.array([0.0], dtype=np.float32),
    ])


# ---------------------------------------------------------------------------
# S7 — Оракул (безпосередньо з файлу)
# ---------------------------------------------------------------------------

class OracleStrategy(Strategy):
    """Повертає референсні (m*, k*) з заздалегідь обчисленого оракульного файлу."""
    name = "Oracle"

    def __init__(self, m_star: np.ndarray, k_star: np.ndarray):
        self.m_star = m_star
        self.k_star = k_star

    def pick_by_index(self, idx: int) -> Tuple[float, float]:
        return float(self.m_star[idx]), float(self.k_star[idx])

    def pick(self, inst: Instance) -> Tuple[float, float]:
        # У бенчмарку завжди використовуємо pick_by_index.
        raise RuntimeError("OracleStrategy: використовуйте pick_by_index(idx).")


# ---------------------------------------------------------------------------
# Додаткові не-AI baselines (S8–S13) — для повноти порівняння
# ---------------------------------------------------------------------------

def _solver_score(inst: Instance, m: float, k: float,
                  eps: float, max_iter: int) -> float:
    """Цільова функція для пошукових baselines: n_iter якщо збігся,
    інакше штраф (max_iter + 100)."""
    res = solve_mcf(
        inst.A0, inst.A1, inst.A2, inst.A3, m=m, k=k,
        eps=eps, max_iter=max_iter, record_history=False,
    )
    if res.converged:
        return float(res.n_iter)
    return float(max_iter + 100)


class MeanPredictorStrategy(Strategy):
    """Завжди повертає середнє (m*, k*) з тренувального набору.
    Найпростіший baseline — показує, скільки виграє «осмислений» вибір
    проти константи."""
    name = "MeanPredictor"

    def __init__(self, m_mean: float, k_mean: float):
        self.m_mean = float(m_mean)
        self.k_mean = float(k_mean)

    @classmethod
    def fit(cls, m_star: np.ndarray, k_star: np.ndarray) -> "MeanPredictorStrategy":
        return cls(m_mean=float(np.mean(m_star)),
                   k_mean=float(np.mean(k_star)))

    def pick(self, inst: Instance) -> Tuple[float, float]:
        return self.m_mean, self.k_mean


class GridSearchStrategy(Strategy):
    """Регулярна сітка (m, k) у заданих межах; оцінює солвер у кожній точці.
    Прямий аналог `grid` з статті про кортежі."""
    name = "GridSearch"

    def __init__(
        self,
        bounds: Tuple[Tuple[float, float], Tuple[float, float]] = (
            (-30.0, 50.0), (-30.0, 50.0)
        ),
        n_calls: int = 25,
        eps: float = 1e-6,
        max_iter: int = 300,
    ):
        self.bounds = bounds
        self.n_calls = int(n_calls)
        self.eps = eps
        self.max_iter = max_iter
        # Сторона сітки: округляємо до квадрата ≈ n_calls.
        self.side = max(2, int(round(np.sqrt(self.n_calls))))
        self.last_solver_calls = 0

    def pick(self, inst: Instance) -> Tuple[float, float]:
        ms = np.linspace(self.bounds[0][0], self.bounds[0][1], self.side)
        ks = np.linspace(self.bounds[1][0], self.bounds[1][1], self.side)
        best = (float(ms[0]), float(ks[0]))
        best_score = float("inf")
        n = 0
        for m in ms:
            for k in ks:
                n += 1
                s = _solver_score(inst, float(m), float(k),
                                  self.eps, self.max_iter)
                if s < best_score:
                    best_score = s
                    best = (float(m), float(k))
        self.last_solver_calls = n
        return best


class RandomSearchStrategy(Strategy):
    """Рівномірний випадковий пошук у межах. Прямий аналог `pure_random`
    з статті про кортежі."""
    name = "RandomSearch"

    def __init__(
        self,
        bounds: Tuple[Tuple[float, float], Tuple[float, float]] = (
            (-30.0, 50.0), (-30.0, 50.0)
        ),
        n_calls: int = 25,
        eps: float = 1e-6,
        max_iter: int = 300,
        seed: int = 0,
    ):
        self.bounds = bounds
        self.n_calls = int(n_calls)
        self.eps = eps
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)
        self.last_solver_calls = 0

    def pick(self, inst: Instance) -> Tuple[float, float]:
        lo_m, hi_m = self.bounds[0]
        lo_k, hi_k = self.bounds[1]
        ms = self.rng.uniform(lo_m, hi_m, size=self.n_calls)
        ks = self.rng.uniform(lo_k, hi_k, size=self.n_calls)
        best = (float(ms[0]), float(ks[0]))
        best_score = float("inf")
        for m, k in zip(ms, ks):
            s = _solver_score(inst, float(m), float(k),
                              self.eps, self.max_iter)
            if s < best_score:
                best_score = s
                best = (float(m), float(k))
        self.last_solver_calls = self.n_calls
        return best


class NelderMeadStrategy(Strategy):
    """Локальна оптимізація методом Нелдера-Міда від фіксованої стартової
    точки. Класичний градієнт-вільний baseline."""
    name = "NelderMead"

    def __init__(
        self,
        start: Tuple[float, float] = (10.0, 10.0),
        max_iter_opt: int = 25,
        eps: float = 1e-6,
        max_iter: int = 300,
        bounds: Tuple[Tuple[float, float], Tuple[float, float]] = (
            (-30.0, 50.0), (-30.0, 50.0)
        ),
    ):
        self.start = (float(start[0]), float(start[1]))
        self.max_iter_opt = int(max_iter_opt)
        self.eps = eps
        self.max_iter = max_iter
        self.bounds = bounds
        self.last_solver_calls = 0

    def pick(self, inst: Instance) -> Tuple[float, float]:
        from scipy.optimize import minimize
        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            m = float(np.clip(x[0], self.bounds[0][0], self.bounds[0][1]))
            k = float(np.clip(x[1], self.bounds[1][0], self.bounds[1][1]))
            return _solver_score(inst, m, k, self.eps, self.max_iter)

        res = minimize(
            f, x0=np.array(self.start, dtype=float),
            method="Nelder-Mead",
            options=dict(maxiter=self.max_iter_opt,
                         maxfev=self.max_iter_opt, xatol=0.5, fatol=0.5),
        )
        self.last_solver_calls = calls["n"]
        m = float(np.clip(res.x[0], self.bounds[0][0], self.bounds[0][1]))
        k = float(np.clip(res.x[1], self.bounds[1][0], self.bounds[1][1]))
        return m, k


class HeuristicStrategy(Strategy):
    """Аналітична евристика від норм/обумовленості коефіцієнтів.
    Без навчання, без пошуку — лише формула. Показує, чи можна
    «вгадати» (m, k) ручною інженерією ознак."""
    name = "Heuristic"

    def __init__(self, c_m: float = 8.0, c_k: float = 6.0,
                 m_bounds: Tuple[float, float] = (-30.0, 50.0),
                 k_bounds: Tuple[float, float] = (-30.0, 50.0)):
        self.c_m = float(c_m)
        self.c_k = float(c_k)
        self.m_bounds = m_bounds
        self.k_bounds = k_bounds

    def pick(self, inst: Instance) -> Tuple[float, float]:
        # m ~ масштабується з логарифмом обумовленості A_2 (важка матриця),
        # k ~ зі співвідношенням норм A_3 і A_1 (баланс старшого/молодшого).
        try:
            cond_a2 = float(np.linalg.cond(inst.A2))
        except np.linalg.LinAlgError:
            cond_a2 = 1.0
        cond_a2 = max(cond_a2, 1.0)
        norm_a1 = float(np.linalg.norm(inst.A1)) + 1e-12
        norm_a3 = float(np.linalg.norm(inst.A3)) + 1e-12
        m = self.c_m * np.log10(cond_a2 + 1.0)
        k = self.c_k * (norm_a3 / norm_a1)
        m = float(np.clip(m, self.m_bounds[0], self.m_bounds[1]))
        k = float(np.clip(k, self.k_bounds[0], self.k_bounds[1]))
        return m, k


class KNNRegressorStrategy(Strategy):
    """k-NN регресор у просторі ознак: усереднює (m*, k*) k найближчих
    тренувальних інстансів. Не-параметричний, не-нейромережевий baseline."""
    name = "kNN"

    def __init__(self, knn, x_std):
        self.knn = knn
        self.x_std = x_std

    @classmethod
    def fit(cls, X: np.ndarray, m_star: np.ndarray, k_star: np.ndarray,
            n_neighbors: int = 10) -> "KNNRegressorStrategy":
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        y = np.stack([m_star, k_star], axis=1)
        knn = KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance")
        knn.fit(Xs, y)
        return cls(knn=knn, x_std=scaler)

    def pick(self, inst: Instance) -> Tuple[float, float]:
        feats = extract_features(inst).reshape(1, -1)
        Xs = self.x_std.transform(feats)
        mk = self.knn.predict(Xs)[0]
        return float(mk[0]), float(mk[1])
