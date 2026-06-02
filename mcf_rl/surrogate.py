"""Сурогатна модель: MLP, що передбачає (m*, k*) за ознаками інстансу.

Базова архітектура: 3-шаровий MLP з ReLU, навчається на (X = features,
y = (m*, k*)) методом MSE. Ознаки та цілі стандартизуються перед навчанням.
Збереження/завантаження — у вигляді одного .pt-набору (state_dict + статистики
нормалізації).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Стандартизатор
# ---------------------------------------------------------------------------

@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd < 1e-8] = 1.0  # запобігаємо діленню на ~0
        return cls(mean=mu, std=sd)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def inverse(self, X: np.ndarray) -> np.ndarray:
        return X * self.std + self.mean


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

class SurrogateMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Tuple[int, ...] = (128, 128),
                 out_dim: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Навчання
# ---------------------------------------------------------------------------

def train_surrogate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int = 200,
    batch: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    hidden: Tuple[int, ...] = (128, 128),
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Навчити сурогат і повернути словник {model, x_std, y_std, history}."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_std = Standardizer.fit(X_train)
    y_std = Standardizer.fit(y_train)

    Xtr = torch.tensor(x_std.transform(X_train), dtype=torch.float32)
    Ytr = torch.tensor(y_std.transform(y_train), dtype=torch.float32)
    Xva = torch.tensor(x_std.transform(X_val), dtype=torch.float32)
    Yva = torch.tensor(y_std.transform(y_val), dtype=torch.float32)

    model = SurrogateMLP(in_dim=X_train.shape[1], hidden=hidden, out_dim=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=batch, shuffle=True)

    history = dict(train=[], val=[])
    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        n = 0
        for xb, yb in loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * xb.size(0)
            n += xb.size(0)
        tr_loss /= max(n, 1)
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva), Yva))

        history["train"].append(tr_loss)
        history["val"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (ep % max(1, epochs // 20) == 0 or ep == 1):
            print(f"  епоха {ep:4d}/{epochs}  train={tr_loss:.4f}  "
                  f"val={val_loss:.4f}", flush=True)

    model.load_state_dict(best_state)
    return dict(model=model, x_std=x_std, y_std=y_std, history=history,
                best_val=best_val)


def predict_mk(bundle: dict, X: np.ndarray) -> np.ndarray:
    """Повернути передбачену (m, k) у вихідному масштабі."""
    model = bundle["model"]
    x_std: Standardizer = bundle["x_std"]
    y_std: Standardizer = bundle["y_std"]
    model.eval()
    with torch.no_grad():
        Xn = torch.tensor(x_std.transform(X), dtype=torch.float32)
        Yn = model(Xn).cpu().numpy()
    return y_std.inverse(Yn)


def save_bundle(path: str, bundle: dict) -> None:
    model = bundle["model"]
    hidden = tuple(
        m.out_features for m in model.net if isinstance(m, nn.Linear)
    )[:-1]
    torch.save(
        dict(
            state_dict=model.state_dict(),
            in_dim=model.net[0].in_features,
            hidden=hidden,
            x_mean=bundle["x_std"].mean, x_std=bundle["x_std"].std,
            y_mean=bundle["y_std"].mean, y_std=bundle["y_std"].std,
            history=bundle["history"],
        ),
        path,
    )


def load_bundle(path: str) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = SurrogateMLP(in_dim=blob["in_dim"], hidden=blob["hidden"], out_dim=2)
    model.load_state_dict(blob["state_dict"])
    return dict(
        model=model,
        x_std=Standardizer(mean=blob["x_mean"], std=blob["x_std"]),
        y_std=Standardizer(mean=blob["y_mean"], std=blob["y_std"]),
        history=blob.get("history", {}),
    )
