"""Training utilities for LoRA fine-tuning of the SurrogateTimesFM model.

Provides loss functions, a DataLoader factory, single-epoch train/validate
loops, an early-stopping callback, and the end-to-end :func:`train_model`
orchestrator.
"""

import copy
import os
import random
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_all_seeds(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch.

    Args:
        seed: Integer seed value (default 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset / DataLoader
# ---------------------------------------------------------------------------


class _WindowDataset(Dataset):
    """PyTorch Dataset wrapping a list of sliding window dicts."""

    def __init__(self, windows: list[dict]) -> None:
        self.contexts = [torch.tensor(w["context"], dtype=torch.float32) for w in windows]
        self.targets = [torch.tensor(w["target"], dtype=torch.float32) for w in windows]

    def __len__(self) -> int:
        return len(self.contexts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.contexts[idx], self.targets[idx]


def create_dataloader(
    windows: list[dict],
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Create a :class:`~torch.utils.data.DataLoader` from a list of window dicts.

    Each window dict must contain ``'context'`` (np.ndarray of shape
    ``(context_len,)``) and ``'target'`` (np.ndarray of shape ``(horizon,)``).

    Args:
        windows: List of window dicts produced by the preprocessing module.
        batch_size: Mini-batch size.
        shuffle: Whether to shuffle at each epoch (default True).
        seed: Generator seed for deterministic shuffling (default 42).

    Returns:
        A :class:`~torch.utils.data.DataLoader` yielding
        ``(context, target)`` tensor pairs.
    """
    dataset = _WindowDataset(windows)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator if shuffle else None,
    )


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------


def directional_loss(
    forecast_path: torch.Tensor,
    target_path: torch.Tensor,
) -> torch.Tensor:
    """Differentiable directional loss on the h-step forecast endpoint.

    Compares the direction of the forecast endpoint to the direction of the
    true endpoint, both measured relative to the z-score origin (0).  Uses
    :func:`~torch.nn.functional.binary_cross_entropy_with_logits` so that
    the loss is smooth and compatible with gradient-based optimisation.

    The logit is the predicted endpoint value (positive = model predicts
    up-move from zero); the label is 1 if the true endpoint is positive.

    # Custom — Context7 found no library equivalent (paper loss term,
    # differentiable BCE on endpoint direction).

    Args:
        forecast_path: Predicted z-score paths, shape ``(B, H)``.
        target_path: Ground-truth z-score paths, shape ``(B, H)``.

    Returns:
        Scalar loss tensor.
    """
    y_hat = forecast_path[:, -1]        # (B,) — predicted h-step endpoint
    y_target = target_path[:, -1]       # (B,) — true h-step endpoint
    # Reference point is 0 in z-score space
    logits = y_hat                       # positive → predicts up from mean
    labels = (y_target > 0.0).float()   # 1 if true endpoint is above mean
    return F.binary_cross_entropy_with_logits(logits, labels)


def combined_loss(
    forecast_path: torch.Tensor,
    target_path: torch.Tensor,
    alpha: float = 0.3,
) -> torch.Tensor:
    """Weighted combination of MSE and directional endpoint loss.

    ``L = MSE(forecast, target) + α · directional_loss(forecast, target)``

    Args:
        forecast_path: Predicted z-score paths, shape ``(B, H)``.
        target_path: Ground-truth z-score paths, shape ``(B, H)``.
        alpha: Weight on the directional loss term (default 0.3).

    Returns:
        Scalar combined loss tensor.
    """
    mse = F.mse_loss(forecast_path, target_path)
    dir_loss = directional_loss(forecast_path, target_path)
    return mse + alpha * dir_loss


# ---------------------------------------------------------------------------
# Forward pass helper (training mode, with gradients)
# ---------------------------------------------------------------------------


def _surrogate_forward(
    model: "SurrogateTimesFM",  # noqa: F821
    context_batch: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    """Run SurrogateTimesFM forward pass with gradient tracking.

    Unlike :meth:`SurrogateTimesFM.forecast`, this function does NOT wrap
    the computation in ``torch.no_grad()``, allowing gradients to flow for
    backpropagation.

    Args:
        model: A :class:`~src.model.SurrogateTimesFM` instance.
        context_batch: Batched context tensor, shape ``(B, context_len)``.
        horizon: Number of forecast steps to return (truncated from 128).

    Returns:
        Forecast tensor of shape ``(B, horizon)``.
    """
    # context_batch: (B, T)  →  LSTM expects (B, T, 1)
    ctx = context_batch.unsqueeze(-1)
    out, _ = model.lstm(ctx)
    last_hidden = out[:, -1, :]               # (B, hidden_size)
    pred = model.output_head(last_hidden)     # (B, 128)
    if model.lora_enabled and model._lora_A is not None:
        pred = pred + model._lora_B(model._lora_A(last_hidden))
    return pred[:, :horizon]                  # (B, horizon)


# ---------------------------------------------------------------------------
# Single-epoch loops
# ---------------------------------------------------------------------------


def train_epoch(
    model: "SurrogateTimesFM",  # noqa: F821
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    grad_clip: float = 1.0,
) -> float:
    """Run one training epoch.

    Args:
        model: The surrogate model instance.
        dataloader: DataLoader yielding ``(context, target)`` batches.
        optimizer: Parameter optimiser (e.g. AdamW).
        scheduler: Learning-rate scheduler stepped once per batch
            (e.g. :class:`~torch.optim.lr_scheduler.CosineAnnealingWarmRestarts`).
        grad_clip: Maximum L2 norm for gradient clipping (default 1.0).

    Returns:
        Mean combined loss over all batches in the epoch.
    """
    model.train_mode()
    total_loss = 0.0
    n_batches = 0

    for context_batch, target_batch in dataloader:
        horizon = target_batch.shape[1]
        forecast = _surrogate_forward(model, context_batch, horizon)
        loss = combined_loss(forecast, target_batch)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def validate_epoch(
    model: "SurrogateTimesFM",  # noqa: F821
    dataloader: DataLoader,
) -> float:
    """Run one validation epoch without gradient computation.

    Args:
        model: The surrogate model instance.
        dataloader: DataLoader yielding ``(context, target)`` batches.

    Returns:
        Mean combined loss over all batches.
    """
    model.eval_mode()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for context_batch, target_batch in dataloader:
            horizon = target_batch.shape[1]
            forecast = _surrogate_forward(model, context_batch, horizon)
            loss = combined_loss(forecast, target_batch)
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------


class EarlyStopping:
    """Patience-based early stopping with best-weight restoration.

    Tracks validation loss across epochs and signals when training should
    stop because no improvement has been seen for ``patience`` consecutive
    epochs (subject to a ``min_epochs`` burn-in period).

    Args:
        patience: Maximum consecutive epochs without improvement before
            stopping (default 15).
        min_epochs: Minimum number of epochs that must elapse before
            stopping is considered (default 30).
    """

    def __init__(self, patience: int = 15, min_epochs: int = 30) -> None:
        self.patience = patience
        self.min_epochs = min_epochs
        self.best_loss: float = float("inf")
        self.epochs_without_improvement: int = 0
        self.best_state: dict | None = None
        self._best_epoch: int = 0

    def step(
        self,
        val_loss: float,
        epoch: int,
        model: "SurrogateTimesFM",  # noqa: F821
    ) -> bool:
        """Update state and decide whether to stop training.

        Args:
            val_loss: Validation loss for the current epoch.
            epoch: Current epoch index (0-based).
            model: The model whose weights are snapshotted on improvement.

        Returns:
            ``True`` if training should stop, ``False`` otherwise.
        """
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.epochs_without_improvement = 0
            self.best_state = copy.deepcopy(model.state_dict())
            self._best_epoch = epoch
        else:
            self.epochs_without_improvement += 1

        should_stop = (
            epoch >= self.min_epochs
            and self.epochs_without_improvement >= self.patience
        )
        return should_stop

    def restore_best(self, model: "SurrogateTimesFM") -> None:  # noqa: F821
        """Load the best-seen weights back into the model.

        Args:
            model: The model to restore.

        Raises:
            RuntimeError: If no best state has been recorded yet.
        """
        if self.best_state is None:
            raise RuntimeError("No best state recorded; cannot restore.")
        model.load_state_dict(self.best_state)


# ---------------------------------------------------------------------------
# End-to-end training loop
# ---------------------------------------------------------------------------


def train_model(
    model: "SurrogateTimesFM",  # noqa: F821
    train_windows: list[dict],
    val_windows: list[dict],
    batch_size: int = 512,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    max_epochs: int = 80,
    min_epochs: int = 30,
    patience: int = 15,
    grad_clip: float = 1.0,
    seed: int = 42,
    context_len: int = 512,
    save_path: str | None = None,
) -> dict:
    """Train a :class:`~src.model.SurrogateTimesFM` model.

    Uses AdamW optimisation with cosine annealing warm restarts and
    patience-based early stopping.  The best validation-loss checkpoint is
    restored after training.

    Args:
        model: Surrogate model instance (already initialised with or without LoRA).
        train_windows: Training windows from the preprocessing module.
        val_windows: Validation windows.
        batch_size: Mini-batch size (default 512).
        lr: Initial learning rate for AdamW (default 1e-4).
        weight_decay: AdamW weight-decay coefficient (default 0.01).
        max_epochs: Hard upper bound on training epochs (default 80).
        min_epochs: Burn-in period before early stopping activates (default 30).
        patience: Patience for early stopping in epochs (default 15).
        grad_clip: Gradient L2 norm clip value (default 1.0).
        seed: Global seed for reproducibility (default 42).
        context_len: Context length (informational; not used directly here).
        save_path: If provided, the best model state dict is saved to this
            path as a ``.pt`` file.

    Returns:
        Dict with keys:
            - ``'best_epoch'``: epoch index of best validation loss
            - ``'best_val_loss'``: best recorded validation loss
            - ``'train_losses'``: list of per-epoch training losses
            - ``'val_losses'``: list of per-epoch validation losses
    """
    set_all_seeds(seed)

    train_loader = create_dataloader(train_windows, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = create_dataloader(val_windows, batch_size=batch_size, shuffle=False, seed=seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Cosine annealing warm restarts: T_0 epochs per cycle, T_mult=2 doubles each cycle
    steps_per_epoch = max(len(train_loader), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=steps_per_epoch * 10,   # first restart after 10 epochs
        T_mult=2,
    )

    early_stopping = EarlyStopping(patience=patience, min_epochs=min_epochs)
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(max_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, grad_clip)
        val_loss = validate_epoch(model, val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if early_stopping.step(val_loss, epoch, model):
            break

    early_stopping.restore_best(model)

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return {
        "best_epoch": early_stopping._best_epoch,
        "best_val_loss": early_stopping.best_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
    }
