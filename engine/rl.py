"""Reinforcement-learning style online meta-allocator.

The allocator treats each base expert as an arm and learns, prequentially, how
much weight to give it using exponentiated-gradient (Hedge) updates on realized
log-loss, shrunk toward the validation champion weights. It is an online
no-regret learner (a contextual-free bandit policy over expert arms), applied
to the scalar standardized expert logits. No neural policy gradients or
simulators are claimed.
"""
from __future__ import annotations

import math

import numpy as np

ETA_DEFAULT = 3.0
PRIOR_STRENGTH_DEFAULT = 25.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-(y * math.log(p) + (1.0 - y) * math.log(1.0 - p)))


def hedge_weights(prior, loss_sums, n_updates, eta: float = ETA_DEFAULT,
                  prior_strength: float = PRIOR_STRENGTH_DEFAULT):
    """Exponentiated-gradient weights shrunk toward the champion prior."""
    prior = np.maximum(np.asarray(prior, dtype=np.float64), 0.0)
    if prior.sum() <= 0:
        prior = np.ones_like(prior)
    loss_sums = np.asarray(loss_sums, dtype=np.float64)
    if n_updates <= 0 or loss_sums.shape != prior.shape:
        return prior.copy()
    avg = loss_sums / float(n_updates)
    logits = -eta * (avg - avg.min())
    exp = np.exp(np.clip(logits, -50.0, 0.0))
    hedge = exp / exp.sum()
    alpha = float(n_updates) / (float(n_updates) + prior_strength)
    weights = (1.0 - alpha) * prior + alpha * hedge * prior.sum()
    return weights.astype(np.float64)


def init_policy(prior, enabled: bool = False):
    prior = np.maximum(np.asarray(prior, dtype=np.float64), 0.0)
    if prior.sum() <= 0:
        prior = np.ones_like(prior)
    return {
        "prior": prior,
        "loss_sums": np.zeros_like(prior),
        "n_updates": 0,
        "weights": prior.copy(),
        "enabled": bool(enabled),
    }


def update_policy(policy: dict, scaled_logits, y: float,
                  eta: float = ETA_DEFAULT, prior_strength: float = PRIOR_STRENGTH_DEFAULT) -> dict:
    """Apply one realized outcome to the exponentiated-gradient policy."""
    z = np.asarray(scaled_logits, dtype=np.float64)
    p = _sigmoid(z)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    losses = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    policy["loss_sums"] = np.asarray(policy["loss_sums"], dtype=np.float64) + losses
    policy["n_updates"] = int(policy["n_updates"]) + 1
    policy["weights"] = hedge_weights(policy["prior"], policy["loss_sums"], policy["n_updates"], eta, prior_strength)
    return policy


def simulate_prequential(scaled_logits: np.ndarray, y: np.ndarray, init_weights: np.ndarray,
                         eta: float = ETA_DEFAULT, prior_strength: float = PRIOR_STRENGTH_DEFAULT):
    """Causal prequential RL-Hedge simulation.

    Returns per-row probabilities (computed BEFORE observing each y), log-loss,
    accuracy, final weights and number of updates.
    """
    Z = np.asarray(scaled_logits, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    n, d = Z.shape
    prior = np.maximum(np.asarray(init_weights, dtype=np.float64), 0.0)
    if prior.sum() <= 0:
        prior = np.ones(d, dtype=np.float64)
    loss_sums = np.zeros(d, dtype=np.float64)
    weights = prior.copy()
    preds = np.empty(n, dtype=np.float64)
    for i in range(n):
        preds[i] = _sigmoid(Z[i] @ weights)
        p_e = np.clip(_sigmoid(Z[i]), 1e-6, 1.0 - 1e-6)
        losses = -(yy[i] * np.log(p_e) + (1.0 - yy[i]) * np.log(1.0 - p_e))
        loss_sums += losses
        weights = hedge_weights(prior, loss_sums, i + 1, eta, prior_strength)
    logloss = -np.mean(yy * np.log(np.clip(preds, 1e-6, 1 - 1e-6)) + (1 - yy) * np.log(np.clip(1 - preds, 1e-6, 1 - 1e-6)))
    acc = float(((preds >= 0.5).astype(int) == yy.astype(int)).mean()) if n else 0.0
    return {"preds": preds, "log_loss": float(logloss), "accuracy": acc, "weights": weights,
            "n_updates": n}


def weights_to_logit(model_mean, model_scale, weights, logits):
    """Apply a weight vector as a linear blend of standardized expert logits."""
    z = (np.asarray(logits, dtype=np.float64) - np.asarray(model_mean, dtype=np.float64)) / np.asarray(model_scale, dtype=np.float64)
    return float(z @ np.asarray(weights, dtype=np.float64))
