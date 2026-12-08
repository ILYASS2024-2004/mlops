"""BLAS-vectorized Multi-Layer Perceptron (MLP) mirroring the Lab 1 architecture.

Implements the exact neural network design from Lab 1 without heavy framework runtime issues:
- Dense layers with He (Kaiming) Normal initialization + ReLU activations + optional Dropout
- L2 weight decay regularization
- Element-wise Huber, MSE, or MAE loss with full `sample_weight` support (Section 19)
- RMSProp and Adam optimizers
- ReduceLROnPlateau learning rate scheduler + EarlyStopping with best-weight restoration
- Fast portable serialization via `joblib`
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def set_seed(seed: int = 42) -> None:
    """Set NumPy global random seed for reproducibility."""
    np.random.seed(seed)


@dataclass
class MLPConfig:
    """Architecture hyperparameters for HousingMLP."""

    n_inputs: int
    n_hidden: int = 4
    n_neurons: int = 128
    dropout_rate: float = 0.0
    l2_lambda: float = 1e-4


class HousingMLP:
    """Pure NumPy (BLAS-accelerated) Multi-Layer Perceptron for housing price regression."""

    def __init__(self, config: MLPConfig, seed: int = 42) -> None:
        self.config = config
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._init_parameters(seed=seed)

    def _init_parameters(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        dims = [self.config.n_inputs] + [self.config.n_neurons] * self.config.n_hidden + [1]
        self.weights = []
        self.biases = []

        for idx in range(len(dims) - 1):
            fan_in, fan_out = dims[idx], dims[idx + 1]
            is_output = idx == len(dims) - 2
            if is_output:
                # Glorot/Xavier uniform for linear output layer
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                w = rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)
            else:
                # He normal for ReLU hidden layers
                std = np.sqrt(2.0 / fan_in)
                w = rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)

    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray | None]]]:
        """Forward pass returning predictions (1D) and layer caches for backpropagation."""
        a = np.asarray(X, dtype=np.float32)
        caches: list[dict[str, np.ndarray | None]] = []
        n_layers = len(self.weights)
        keep_prob = 1.0 - self.config.dropout_rate

        for idx in range(n_layers):
            z = a @ self.weights[idx] + self.biases[idx]
            is_hidden = idx < n_layers - 1
            dropout_mask: np.ndarray | None = None

            if is_hidden:
                a_next = np.maximum(z, 0.0)
                if training and self.config.dropout_rate > 0.0:
                    gen = rng if rng is not None else np.random.default_rng()
                    dropout_mask = (gen.random(a_next.shape) < keep_prob).astype(
                        np.float32
                    ) / keep_prob
                    a_next = a_next * dropout_mask
            else:
                a_next = z

            caches.append({"a_prev": a, "z": z, "mask": dropout_mask})
            a = a_next

        return a.reshape(-1), caches

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Inference forward pass (no dropout)."""
        preds, _ = self.forward(X, training=False)
        return preds

    def get_state(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "weights": [w.copy() for w in self.weights],
            "biases": [b.copy() for b in self.biases],
        }

    def load_state(self, state: dict[str, Any]) -> None:
        self.weights = [w.copy() for w in state["weights"]]
        self.biases = [b.copy() for b in state["biases"]]


def _loss_and_grad(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    loss_name: str,
    huber_delta: float,
) -> tuple[float, np.ndarray]:
    """Compute weighted scalar loss and gradient dL/dy_pred."""
    err = y_pred - y_true
    abs_err = np.abs(err)
    n = float(len(y_pred))
    name = loss_name.lower()

    if name == "huber":
        is_small = abs_err <= huber_delta
        elem_loss = np.where(is_small, 0.5 * err**2, huber_delta * (abs_err - 0.5 * huber_delta))
        elem_grad = np.where(is_small, err, huber_delta * np.sign(err))
    elif name == "mse":
        elem_loss = 0.5 * err**2
        elem_grad = err
    elif name == "mae":
        elem_loss = abs_err
        elem_grad = np.sign(err)
    else:
        raise ValueError(f"Unsupported loss function: {loss_name}")

    weighted_loss = float(np.mean(elem_loss * weights))
    grad_y = (elem_grad * weights / n).astype(np.float32)
    return weighted_loss, grad_y


def compute_rich_sample_weights(
    y_raw: np.ndarray,
    n_quantiles: int = 5,
    alpha: float = 3.0,
) -> np.ndarray:
    """Assign higher sample weights (`alpha`) to the top price quantile (Lab 1 Section 19)."""
    bins = pd.Series(pd.qcut(y_raw, q=n_quantiles, duplicates="drop"))
    last_bin = bins.cat.categories[-1]
    weights = np.ones(len(y_raw), dtype=np.float32)
    weights[(bins == last_bin).to_numpy()] = float(alpha)
    return weights


def eval_predictions_raw(y_true_raw: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Invert log1p predictions back to real price scale ($100k) and compute RMSE, MAE, R²."""
    y_pred_raw = np.expm1(np.asarray(y_pred_log, dtype=float)).ravel()
    y_true = np.asarray(y_true_raw, dtype=float).ravel()

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_raw)))
    mae = float(mean_absolute_error(y_true, y_pred_raw))
    r2 = float(r2_score(y_true, y_pred_raw))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def train_mlp(
    X_train: np.ndarray,
    y_train_log: np.ndarray,
    X_val: np.ndarray,
    y_val_log: np.ndarray,
    mlp_config: MLPConfig,
    training_cfg: dict[str, Any],
    sample_weight_train: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[HousingMLP, dict[str, list[float]]]:
    """Train HousingMLP with mini-batch Adam/RMSProp, ReduceLROnPlateau, and EarlyStopping."""
    rng = np.random.default_rng(seed)
    model = HousingMLP(mlp_config, seed=seed)

    X_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train_log, dtype=np.float32).ravel()
    X_va = np.asarray(X_val, dtype=np.float32)
    y_va = np.asarray(y_val_log, dtype=np.float32).ravel()

    w_tr = (
        np.ones(len(X_tr), dtype=np.float32)
        if sample_weight_train is None
        else np.asarray(sample_weight_train, dtype=np.float32).ravel()
    )
    w_va = np.ones(len(X_va), dtype=np.float32)

    optimizer_name = str(training_cfg.get("optimizer", "RMSProp")).lower()
    if optimizer_name not in {"adam", "rmsprop"}:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    loss_name = str(training_cfg.get("loss", "huber"))
    huber_delta = float(training_cfg.get("huber_delta", 1.0))
    lr = float(training_cfg.get("learning_rate", 1e-3))
    batch_size = int(training_cfg.get("batch_size", 128))
    epochs = int(training_cfg.get("epochs", 150))
    es_patience = int(training_cfg.get("early_stopping_patience", 20))
    lr_factor = float(training_cfg.get("lr_scheduler_factor", 0.5))
    lr_patience = int(training_cfg.get("lr_scheduler_patience", 5))
    min_lr = float(training_cfg.get("min_lr", 1e-6))
    l2_lambda = float(mlp_config.l2_lambda)

    # Optimizer state buffers
    m_w = [np.zeros_like(w) for w in model.weights]
    v_w = [np.zeros_like(w) for w in model.weights]
    m_b = [np.zeros_like(b) for b in model.biases]
    v_b = [np.zeros_like(b) for b in model.biases]
    step = 0
    beta1, beta2, rho, eps = 0.9, 0.999, 0.9, 1e-7

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.get_state())
    es_counter = 0
    lr_counter = 0

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "lr": []}
    n_samples = len(X_tr)
    n_layers = len(model.weights)

    for _epoch in range(epochs):
        indices = rng.permutation(n_samples)
        epoch_loss_sum = 0.0

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = X_tr[batch_idx]
            yb = y_tr[batch_idx]
            wb = w_tr[batch_idx]

            preds, caches = model.forward(xb, training=True, rng=rng)
            batch_loss, d_out = _loss_and_grad(preds, yb, wb, loss_name, huber_delta)
            epoch_loss_sum += batch_loss * len(xb)

            # Backpropagation through Dense + ReLU + optional Dropout
            delta = d_out.reshape(-1, 1)
            step += 1

            for layer_idx in range(n_layers - 1, -1, -1):
                cache = caches[layer_idx]
                a_prev = cache["a_prev"]
                assert a_prev is not None

                grad_w = a_prev.T @ delta + l2_lambda * model.weights[layer_idx]
                grad_b = np.sum(delta, axis=0)

                if layer_idx > 0:
                    delta = delta @ model.weights[layer_idx].T
                    prev_cache = caches[layer_idx - 1]
                    mask = prev_cache["mask"]
                    if mask is not None:
                        delta = delta * mask
                    z_prev = prev_cache["z"]
                    assert z_prev is not None
                    delta = delta * (z_prev > 0.0).astype(np.float32)

                # Optimizer parameter update
                if optimizer_name == "adam":
                    m_w[layer_idx] = beta1 * m_w[layer_idx] + (1.0 - beta1) * grad_w
                    v_w[layer_idx] = beta2 * v_w[layer_idx] + (1.0 - beta2) * (grad_w**2)
                    m_b[layer_idx] = beta1 * m_b[layer_idx] + (1.0 - beta1) * grad_b
                    v_b[layer_idx] = beta2 * v_b[layer_idx] + (1.0 - beta2) * (grad_b**2)

                    mw_hat = m_w[layer_idx] / (1.0 - beta1**step)
                    vw_hat = v_w[layer_idx] / (1.0 - beta2**step)
                    mb_hat = m_b[layer_idx] / (1.0 - beta1**step)
                    vb_hat = v_b[layer_idx] / (1.0 - beta2**step)

                    model.weights[layer_idx] -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
                    model.biases[layer_idx] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
                else:  # rmsprop
                    v_w[layer_idx] = rho * v_w[layer_idx] + (1.0 - rho) * (grad_w**2)
                    v_b[layer_idx] = rho * v_b[layer_idx] + (1.0 - rho) * (grad_b**2)
                    model.weights[layer_idx] -= lr * grad_w / (np.sqrt(v_w[layer_idx]) + eps)
                    model.biases[layer_idx] -= lr * grad_b / (np.sqrt(v_b[layer_idx]) + eps)

        train_loss = epoch_loss_sum / max(n_samples, 1)
        val_preds = model.predict(X_va)
        val_loss, _ = _loss_and_grad(val_preds, y_va, w_va, loss_name, huber_delta)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["lr"].append(float(lr))

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.get_state())
            es_counter = 0
            lr_counter = 0
        else:
            es_counter += 1
            lr_counter += 1
            if lr_counter >= lr_patience:
                lr = max(lr * lr_factor, min_lr)
                lr_counter = 0
            if es_counter >= es_patience:
                break

    model.load_state(best_state)
    return model, history


def predict_log(model: HousingMLP, X_scaled: np.ndarray) -> np.ndarray:
    """Run inference and return log1p target predictions."""
    return model.predict(np.asarray(X_scaled, dtype=np.float32))


def save_model_checkpoint(model: HousingMLP, path: str | Path) -> None:
    """Save MLP weights and architecture metadata to a portable joblib artifact."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model.get_state(), checkpoint_path)


def load_model_checkpoint(path: str | Path) -> HousingMLP:
    """Load HousingMLP safely from a persisted joblib artifact."""
    state = joblib.load(Path(path))
    config = MLPConfig(**state["config"])
    model = HousingMLP(config)
    model.load_state(state)
    return model
