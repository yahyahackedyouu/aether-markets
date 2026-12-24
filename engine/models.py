"""Expert models and Born-rule quantum-inspired classifier.

All models here are *classical simulations* of quantum-inspired mathematics. No
quantum hardware is used or claimed. Standardization statistics are fit on the
training split only and reused everywhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

# PyTorch is required only for training QAI/MLP experts. Live inference loads
# pickled numeric parameters and does not need torch installed.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover - optional at inference time
    torch = None
    nn = None
    F = None


def _std_fit(X: np.ndarray):
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = X.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def _std_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((X - mean) / std, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class LinearExpert:
    name: str
    C: float = 0.05
    max_iter: int = 250
    balanced: bool = True

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mean_, self.std_ = _std_fit(X)
        Z = _std_apply(X, self.mean_, self.std_)
        self.clf_ = LogisticRegression(C=self.C, max_iter=self.max_iter, solver="lbfgs", tol=1e-4,
                                       class_weight="balanced" if self.balanced else None)
        self.clf_.fit(Z, y)
        self.coef_ = self.clf_.coef_[0].astype(np.float32)
        self.intercept_ = float(self.clf_.intercept_[0])
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        Z = _std_apply(X, self.mean_, self.std_)
        return (Z @ self.coef_ + self.intercept_).astype(np.float32)

    def export(self) -> dict:
        return {
            "mean": [round(float(v), 6) for v in self.mean_],
            "scale": [round(float(v), 6) for v in self.std_],
            "coef": [round(float(v), 6) for v in self.coef_],
            "intercept": round(self.intercept_, 6),
        }


class QAIExpert:
    """Quantum-inspired amplitude interference (QAI) classifier.

    K latent probability paths each carry an amplitude r_k(x) and a phase
    theta_k(x). The total complex amplitude is A = sum_k r_k exp(i theta_k).
    Born's rule gives I = |A|^2 / (sum_k r_k)^2 in [0, 1], interpreted as P(UP),
    with a learnable temperature/bias. This is a strictly classical neural
    network whose inductive bias is wave interference; it is not a quantum
    device simulation of physical qubits.
    """

    def __init__(self, name="QAI", paths: int = 4, epochs: int = 46,
                 batch_size: int = 4096, lr: float = 0.025, seed: int = 20261224):
        self.name = name
        self.paths = paths
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.mean_, self.std_ = _std_fit(X)
        Z = torch.from_numpy(_std_apply(X, self.mean_, self.std_))
        yt = torch.from_numpy(y.astype(np.float32))
        n, d = Z.shape
        n_pos = float(max(1.0, y.sum()))
        pos_w = torch.tensor(min(4.0, max(0.25, (n - n_pos) / n_pos)), dtype=torch.float32)
        k = self.paths
        self.V = nn.Parameter(torch.randn(k, d, generator=g) * (0.35 / math.sqrt(d)))
        self.U = nn.Parameter(torch.randn(k, d, generator=g) * (0.35 / math.sqrt(d)))
        self.b = nn.Parameter(torch.randn(k, generator=g) * 0.5)
        self.a = nn.Parameter(torch.full((k,), 0.7) + torch.randn(k, generator=g) * 0.2)
        self.out_bias = nn.Parameter(torch.tensor(math.log(k - 1.0)))
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.Adam([self.V, self.U, self.b, self.a, self.out_bias, self.log_temp], lr=self.lr)
        steps_per_epoch = max(1, n // self.batch_size)
        for epoch in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            lr_now = self.lr * (0.5 * (1 + math.cos(math.pi * epoch / self.epochs)) * 0.9 + 0.1)
            for p in opt.param_groups:
                p["lr"] = lr_now
            for s in range(steps_per_epoch):
                idx = perm[s * self.batch_size:(s + 1) * self.batch_size]
                xb, yb = Z[idx], yt[idx]
                phase = xb @ self.V.T + self.b
                amp = F.softplus(xb @ self.U.T + self.a) + 1e-4
                re = (amp * torch.cos(phase)).sum(dim=1)
                im = (amp * torch.sin(phase)).sum(dim=1)
                denom = amp.sum(dim=1).pow(2) + 1e-9
                intensity = ((re * re + im * im) / denom).clamp(1e-6, 1 - 1e-6)
                logit = torch.log(intensity / (1 - intensity)) + self.out_bias
                logit = logit * torch.exp(self.log_temp).clamp(0.2, 4.0)
                loss = F.binary_cross_entropy_with_logits(logit, yb, pos_weight=pos_w)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            self.export_dict = {
                "paths": k,
                "V": self.V.detach().numpy().round(6).tolist(),
                "U": self.U.detach().numpy().round(6).tolist(),
                "b": self.b.detach().numpy().round(6).tolist(),
                "a": self.a.detach().numpy().round(6).tolist(),
                "out_bias": round(float(self.out_bias.detach()), 6),
                "temp": round(float(torch.exp(self.log_temp.detach()).clamp(0.2, 4.0)), 6),
            }
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        Z = _std_apply(X, self.mean_, self.std_)
        V, U = self.export_dict["V"], self.export_dict["U"]
        b = np.asarray(self.export_dict["b"], dtype=np.float32)
        a = np.asarray(self.export_dict["a"], dtype=np.float32)
        phase = Z @ np.asarray(V, dtype=np.float32).T + b
        amp = np.log1p(np.exp(-np.abs(Z @ np.asarray(U, dtype=np.float32).T + a))) + np.maximum(Z @ np.asarray(U, dtype=np.float32).T + a, 0) + 1e-4
        re = (amp * np.cos(phase)).sum(axis=1)
        im = (amp * np.sin(phase)).sum(axis=1)
        intensity = np.clip((re * re + im * im) / (amp.sum(axis=1) ** 2 + 1e-9), 1e-6, 1 - 1e-6)
        logit = (np.log(intensity / (1 - intensity)) + self.export_dict["out_bias"]) * self.export_dict["temp"]
        return logit.astype(np.float32)

    def export(self) -> dict:
        d = dict(self.export_dict)
        d["mean"] = [round(float(v), 6) for v in self.mean_]
        d["scale"] = [round(float(v), 6) for v in self.std_]
        return d


class MLPExpert:
    """Compact deep neural network (24-12) with GELU activations, trained in PyTorch."""

    def __init__(self, name="DeepMLP", hidden=(24, 12), epochs: int = 34,
                 batch_size: int = 1024, lr: float = 3e-3, seed: int = 20261224):
        self.name = name
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        self.mean_, self.std_ = _std_fit(X)
        Z = torch.from_numpy(_std_apply(X, self.mean_, self.std_))
        yt = torch.from_numpy(y.astype(np.float32)).view(-1, 1)
        n, d = Z.shape
        n_pos = float(max(1.0, y.sum()))
        pos_w = torch.tensor(min(4.0, max(0.25, (n - n_pos) / n_pos)), dtype=torch.float32)
        layers: list[nn.Module] = []
        prev = d
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.GELU()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=2e-4)
        steps = max(1, n // self.batch_size)
        self.net.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            lr_now = self.lr * (0.5 * (1 + math.cos(math.pi * epoch / self.epochs)) * 0.9 + 0.1)
            for p in opt.param_groups:
                p["lr"] = lr_now
            for s in range(steps):
                idx = perm[s * self.batch_size:(s + 1) * self.batch_size]
                logit = self.net(Z[idx])
                loss = F.binary_cross_entropy_with_logits(logit, yt[idx], pos_weight=pos_w)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        self.layers_ = []
        for m in self.net:
            if isinstance(m, nn.Linear):
                self.layers_.append({
                    "W": m.weight.detach().numpy().round(6).tolist(),
                    "b": m.bias.detach().numpy().round(6).tolist(),
                })
        self.export_dict = {"layers": self.layers_, "act": "gelu"}
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        Z = _std_apply(X, self.mean_, self.std_)
        h = Z
        for li, layer in enumerate(self.layers_):
            W = np.asarray(layer["W"], dtype=np.float32)
            b = np.asarray(layer["b"], dtype=np.float32)
            h = h @ W.T + b
            if li < len(self.layers_) - 1:
                # GELU (tanh approximation)
                h = 0.5 * h * (1.0 + np.tanh(0.7978845608 * (h + 0.044715 * h ** 3)))
        return h[:, 0].astype(np.float32)

    def export(self) -> dict:
        d = dict(self.export_dict)
        d["mean"] = [round(float(v), 6) for v in self.mean_]
        d["scale"] = [round(float(v), 6) for v in self.std_]
        return d


class GBMExpert:
    def __init__(self, name="GBM", n_estimators: int = 140, seed: int = 20261224):
        self.name = name
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        import lightgbm as lgb
        n = len(y)
        n_pos = float(max(1.0, y.sum()))
        step = min(4.0, max(0.25, (n - n_pos) / n_pos))
        self.model_ = lgb.LGBMClassifier(
            n_estimators=self.n_estimators, learning_rate=0.045, num_leaves=31,
            max_depth=-1, min_child_samples=250, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, scale_pos_weight=step,
            random_state=self.seed, n_jobs=8, verbose=-1, max_bin=63,
        )
        self.model_.fit(X, y)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        p = self.model_.predict_proba(X, num_threads=2)[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).astype(np.float32)

    def export(self) -> dict:
        return {"type": "lightgbm", "note": "Tree ensemble kept server-side; browser uses field experts."}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _fit_simplex_logit_blend(Z: np.ndarray, y: np.ndarray, l2: float = 0.02):
    """Convex, balanced, intercept-free blend of expert logits.

    Parameters: simplex weights w = softmax(raw) and a positive temperature T.
    Logit = T * (Z @ w), where Z is raw logits scaled only by validation std
    (no mean-centering, no intercept). This prevents regime-shift intercepts or
    negative weights from flipping a sensible expert panel. L2 pulls weights
    toward equal weight when validation evidence is weak.
    """
    y = (np.asarray(y) >= 0.5).astype(np.float64)
    n, d = Z.shape
    n_pos = max(1.0, float(y.sum())); n_neg = max(1.0, float(n - y.sum()))
    sw = np.where(y > 0.5, n / (2 * n_pos), n / (2 * n_neg))
    unif = np.full(d, 1.0 / d)

    def obj(theta):
        raw = theta[:d]; logT = float(np.clip(theta[d], -3.0, 3.0))
        e = np.exp(raw - raw.max()); w = e / e.sum()
        T = np.exp(logT)
        lin = Z @ w
        z = T * lin
        loss = float(np.mean(sw * (np.logaddexp(0.0, z) - y * z))) + l2 * float(np.sum((w - unif) ** 2))
        r = sw * (sigmoid(z) - y) / n
        gz = r * T
        gw = Z.T @ gz + 2.0 * l2 * (w - unif)
        g_raw = w * (gw - float(w @ gw))
        g_logT = float(np.sum(gz * lin))
        return loss, np.concatenate([g_raw, [g_logT]])

    x0 = np.concatenate([np.zeros(d), [0.0]])
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 400})
    raw = res.x[:d]
    e = np.exp(raw - raw.max()); w = e / e.sum()
    T = float(np.exp(np.clip(res.x[d], -3.0, 3.0)))
    return (T * w).astype(np.float64), 0.0


def fit_meta(logits_val: np.ndarray, ctx_val: np.ndarray | None, y_val: np.ndarray, l2: float = 0.02):
    """Per-coin convex balanced blend of expert logits (Bayesian prior toward uniform).

    Regime context, interactions and free intercepts were deliberately removed
    after validation diagnostics showed they extrapolate dangerously across
    volatility/sentiment regime shifts. Validation std scaling is fit on validation
    only; mean is fixed at zero and there is no intercept, so probabilities stay
    balanced-prior directional probabilities.
    """
    M = logits_val.astype(np.float32)
    scale = M.std(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    Z = (M / scale).astype(np.float64)
    coef, intercept = _fit_simplex_logit_blend(Z, y_val, l2=l2)
    return {
        "mean": [0.0] * int(M.shape[1]), "scale": scale.tolist(),
        "coef": coef.tolist(), "intercept": float(intercept),
        "n_experts": int(logits_val.shape[1]), "mode": "simplex_balanced_no_intercept",
    }


def _meta_context(ctx: np.ndarray) -> np.ndarray:
    # ctx columns: vol_ratio, hurst_60, entropy_60, ou_z_60, fng_c
    c = np.empty_like(ctx, dtype=np.float32)
    c[:, 0] = np.clip(ctx[:, 0], 0, 5)
    c[:, 1] = ctx[:, 1]
    c[:, 2] = ctx[:, 2]
    c[:, 3] = np.clip(ctx[:, 3], -3, 3)
    c[:, 4] = ctx[:, 4]
    return c


def _meta_design(logits: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    c = _meta_context(ctx)
    parts = [logits.astype(np.float32), c]
    # Gate the linear and tree experts by volatility and fractal regime.
    for j in (0, -1):
        parts.append((logits[:, [j]] * c[:, [0]]).astype(np.float32))
        parts.append((logits[:, [j]] * c[:, [1]]).astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def apply_meta(meta: dict, logits: np.ndarray, ctx: np.ndarray | None = None) -> np.ndarray:
    M = logits.astype(np.float32)
    Z = (M - np.asarray(meta["mean"], dtype=np.float32)) / np.asarray(meta["scale"], dtype=np.float32)
    return (Z @ np.asarray(meta["coef"], dtype=np.float32) + meta["intercept"]).astype(np.float32)


def fit_field_meta(field_logits: np.ndarray, y: np.ndarray, coin_ids=None, n_coins: int | None = None, l2: float = 0.02):
    """Per-coin convex balanced blend of browser field expert logits (3 logits)."""
    out = {}
    if coin_ids is None:
        coin_ids = np.zeros(len(y), dtype=np.int32)
        n_coins = 1
    for cid in range(n_coins or 0):
        mask = coin_ids == cid
        if mask.sum() < 50:
            continue
        X = field_logits[mask]
        yy = y[mask]
        scale = X.std(axis=0, dtype=np.float64).astype(np.float32)
        scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
        Z = (X / scale).astype(np.float64)
        coef, intercept = _fit_simplex_logit_blend(Z, yy, l2=l2)
        out[str(cid)] = {
            "mean": [0.0] * X.shape[1],
            "scale": [round(float(v), 6) for v in scale],
            "coef": [round(float(v), 6) for v in coef],
            "intercept": 0.0,
        }
    return out
