"""Gymnasium-середовище MatrixMCFEnv для навчання RL-агента вибору (m, k).

Епізод
------
Один епізод = один інстанс рівняння. На кожному кроці агент вибирає
дельту (Δm, Δk) ∈ [-2, 2]^2; нові (m, k) застосовуються на ОДНУ ітерацію
МГЛД (з продовженням стану X, Y між кроками). Епізод завершується, коли:
    * відносний крок < eps (УСПІХ → бонус),
    * розбіжність / NaN / переповнення (НЕВДАЧА → штраф),
    * перевищено max_env_steps.

Спостереження
-------------
[ ознаки (64) | log10(Δ_t-history, len=4) | (m_norm, k_norm) | progress ]
де m_norm = m / 50, k_norm = k / 50, progress = step / max_env_steps.

Дія
---
[Δm, Δk] ∈ [-2, 2]^2 (Box).

Винагорода
----------
r_t = -1                                        # сталий cost-per-step
    + α · (log10 Δ_{t-1} - log10 Δ_t)           # прогрес у нев'язці
    + bonus_success  при збіжності
    - penalty_fail   при розбіжності
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None
    spaces = None

from .features import extract_features, feature_dim
from .generator import Instance
from .solver import build_blocks


HISTORY_LEN = 4
M_SCALE = 50.0
K_SCALE = 50.0


@dataclass
class EnvConfig:
    eps: float = 1e-6
    max_env_steps: int = 60
    overflow_thresh: float = 1e15
    cond_thresh: float = 1e14
    reward_alpha: float = 1.0
    bonus_success: float = 50.0
    penalty_fail: float = 50.0
    m_bounds: Tuple[float, float] = (-30.0, 50.0)
    k_bounds: Tuple[float, float] = (-30.0, 50.0)
    init_m: float = 10.0
    init_k: float = 10.0
    action_scale: float = 2.0  # дельта в [-action_scale, action_scale]


def make_observation(
    feats_n: np.ndarray,
    log_delta_hist: Sequence[float],
    m: float, k: float,
    step: int, max_steps: int,
) -> np.ndarray:
    """Зібрати плоский вектор спостереження."""
    hist = list(log_delta_hist)[-HISTORY_LEN:]
    while len(hist) < HISTORY_LEN:
        hist.insert(0, 0.0)
    return np.concatenate([
        feats_n.astype(np.float32),
        np.array(hist, dtype=np.float32),
        np.array([m / M_SCALE, k / K_SCALE], dtype=np.float32),
        np.array([step / max(max_steps, 1)], dtype=np.float32),
    ])


def observation_dim() -> int:
    return feature_dim() + HISTORY_LEN + 2 + 1


class MatrixMCFEnv(gym.Env if gym is not None else object):
    """Gymnasium-середовище для покрокового керування (m, k)."""
    metadata = {"render_modes": []}

    def __init__(
        self,
        instances: Sequence[Instance],
        x_std,
        cfg: Optional[EnvConfig] = None,
        seed: int = 0,
    ):
        if gym is None:
            raise ImportError("gymnasium не встановлено")
        super().__init__()
        self.instances = list(instances)
        self.x_std = x_std
        self.cfg = cfg or EnvConfig()
        self._rng = np.random.default_rng(seed)

        obs_dim = observation_dim()
        # Спостереження попередньо стандартизовані (приблизно нульове середнє,
        # одинична дисперсія для частини "ознак"); решта обмежена.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self._cur_idx: int = 0

    # ------------------------------------------------------------------
    # Допоміжні
    # ------------------------------------------------------------------
    def _action_to_delta(self, action: np.ndarray) -> Tuple[float, float]:
        a = np.clip(action, -1.0, 1.0)
        return (float(a[0]) * self.cfg.action_scale,
                float(a[1]) * self.cfg.action_scale)

    def _do_one_iter(self) -> Tuple[bool, bool, str, float]:
        """Одна МГЛД-ітерація на поточних (m, k); оновлює self.X, self.Y.
        Повертає (converged, diverged, reason, rel_err).
        """
        cfg = self.cfg
        A, B, C, D = build_blocks(
            self.inst.A0, self.inst.A1, self.inst.A2, self.inst.A3,
            self.m, self.k,
        )
        d = self.inst.A0.shape[0]
        kron_X = np.block([[self.X, np.zeros_like(self.X)],
                           [np.zeros_like(self.X), self.X]])
        kron_Y = np.block([[self.Y, np.zeros_like(self.Y)],
                           [np.zeros_like(self.Y), self.Y]])
        M = A @ kron_X + B @ kron_Y + C
        try:
            sv = np.linalg.svd(M, compute_uv=False)
        except np.linalg.LinAlgError:
            return False, True, "inv_error", float("inf")
        if sv[-1] <= 0.0 or sv[0] / sv[-1] > cfg.cond_thresh:
            return False, True, "singular", float("inf")
        try:
            Z = np.linalg.solve(M, D)
        except np.linalg.LinAlgError:
            return False, True, "inv_error", float("inf")
        X_new = Z[:d, :]
        Y_new = Z[d:, :]
        if not (np.all(np.isfinite(X_new)) and np.all(np.isfinite(Y_new))):
            return False, True, "nan_inf", float("inf")
        x_norm = float(np.linalg.norm(X_new, "fro"))
        if x_norm > cfg.overflow_thresh:
            return False, True, "overflow", float("inf")
        diff = float(np.linalg.norm(X_new - self.X, "fro"))
        rel_err = diff / x_norm if x_norm > 1e-30 else diff
        self.X = X_new
        self.Y = Y_new
        # Як у solve_mcf: критерій збіжності перевіряється починаючи з
        # другого кроку, бо на першому X_prev = 0 і rel_err ≈ 1 (артефакт).
        converged = bool(rel_err < cfg.eps and self.step_count >= 2)
        return converged, False, "", rel_err

    # ------------------------------------------------------------------
    # Інтерфейс Gymnasium
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # Опційно — обрати конкретний індекс інстансу.
        if options and "index" in options:
            self._cur_idx = int(options["index"])
        else:
            self._cur_idx = int(self._rng.integers(0, len(self.instances)))
        self.inst = self.instances[self._cur_idx]
        d = self.inst.A0.shape[0]
        self.X = np.zeros((d, d))
        self.Y = np.zeros((d, d))
        self.m = self.cfg.init_m
        self.k = self.cfg.init_k
        self.step_count = 0
        self.log_hist: List[float] = []
        # None означає "перший крок" — shaping-винагорода не нараховується,
        # доки не з'явиться попередній log10(rel_err) для порівняння.
        self.prev_log_delta: Optional[float] = None

        feats = extract_features(self.inst)
        feats_n = self.x_std.transform(feats.reshape(1, -1))[0]
        self._cached_feats_n = feats_n
        obs = make_observation(
            feats_n, self.log_hist, self.m, self.k,
            self.step_count, self.cfg.max_env_steps,
        )
        info = {"instance_index": self._cur_idx}
        return obs.astype(np.float32), info

    def step(self, action: np.ndarray):
        cfg = self.cfg
        dm, dk = self._action_to_delta(np.asarray(action, dtype=float))
        self.m = float(np.clip(self.m + dm, *cfg.m_bounds))
        self.k = float(np.clip(self.k + dk, *cfg.k_bounds))
        self.step_count += 1

        converged, diverged, reason, rel_err = self._do_one_iter()
        log_delta = float(np.log10(max(rel_err, 1e-30)))
        progress = 0.0 if self.prev_log_delta is None else (
            self.prev_log_delta - log_delta
        )
        self.prev_log_delta = log_delta
        self.log_hist.append(log_delta)

        reward = -1.0 + cfg.reward_alpha * progress
        terminated = False
        truncated = False
        info = {
            "rel_err": rel_err, "m": self.m, "k": self.k,
            "reason": reason, "instance_index": self._cur_idx,
        }
        if converged:
            reward += cfg.bonus_success
            terminated = True
            info["status"] = "converged"
        elif diverged:
            reward -= cfg.penalty_fail
            terminated = True
            info["status"] = "diverged"
        elif self.step_count >= cfg.max_env_steps:
            truncated = True
            info["status"] = "max_steps"

        obs = make_observation(
            self._cached_feats_n, self.log_hist, self.m, self.k,
            self.step_count, cfg.max_env_steps,
        )
        return obs.astype(np.float32), float(reward), terminated, truncated, info
