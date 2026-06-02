"""Навчання SAC-агента у MatrixMCFEnv."""
from __future__ import annotations

import os

# Уникаємо BLAS-контенції при векторних env (для Windows).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from mcf_rl.env import MatrixMCFEnv, EnvConfig
from mcf_rl.features import extract_features
from mcf_rl.generator import load_corpus
from mcf_rl.surrogate import Standardizer


TOTAL_STEPS = int(os.environ.get("RL_STEPS", "200000"))


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    insts = load_corpus("data/corpus.npz")
    splits = np.load("data/splits.npz")
    train_idx = splits["train"]
    val_idx = splits["val"]
    train_insts = [insts[i] for i in train_idx]
    val_insts = [insts[i] for i in val_idx]

    print("Підготовка стандартизатора ознак...")
    X = np.stack([extract_features(it) for it in train_insts], axis=0)
    x_std = Standardizer.fit(X)
    np.savez("models/rl_xstd.npz", mean=x_std.mean, std=x_std.std)

    print("Створення env...")
    cfg = EnvConfig(eps=1e-6, max_env_steps=60)
    env = MatrixMCFEnv(train_insts, x_std, cfg, seed=0)
    eval_env = MatrixMCFEnv(val_insts, x_std, cfg, seed=1)

    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import EvalCallback

    print(f"Навчання SAC ({TOTAL_STEPS} кроків)...")
    model = SAC(
        "MlpPolicy", env,
        learning_rate=3e-4,
        buffer_size=200_000,
        batch_size=256,
        gamma=0.99, tau=0.005,
        train_freq=1, gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1, seed=0,
        tensorboard_log="logs/tb_sac",
    )
    eval_cb = EvalCallback(
        eval_env, best_model_save_path="models",
        log_path="logs", eval_freq=10_000, n_eval_episodes=20,
        deterministic=True, render=False,
    )
    model.learn(total_timesteps=TOTAL_STEPS, callback=eval_cb, progress_bar=False)
    model.save("models/sac_final")
    print("Збережено: models/sac_final.zip (та best_model.zip у models/)")


if __name__ == "__main__":
    main()
