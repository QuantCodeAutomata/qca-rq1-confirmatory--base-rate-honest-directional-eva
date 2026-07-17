"""TimesFM model wrapper with LoRA fine-tuning support.

Provides :class:`TimesFMWrapper` as the primary interface for both TimesFM
2.5 (when weights are available) and a lightweight LSTM surrogate used when
GPU resources or model weights are absent.  :class:`SurrogateTimesFM` is also
exported directly for use in the training pipeline.
"""

import itertools
import warnings

import numpy as np


# ---------------------------------------------------------------------------
# Surrogate model
# ---------------------------------------------------------------------------


class SurrogateTimesFM:
    """Lightweight LSTM surrogate that approximates TimesFM behaviour.

    Uses a multi-layer LSTM encoder followed by a linear projection head.
    An optional LoRA-style low-rank correction can be added on top of the
    projection head via :meth:`enable_lora_mode`.

    This surrogate is used when GPU resources or TimesFM weights are
    unavailable.

    # Custom — Context7 found no library equivalent (surrogate for TimesFM
    # on CPU without pretrained weights).

    Args:
        device: Torch device string (default ``'cpu'``).
        hidden_size: LSTM hidden state size (default 64).
        num_layers: Number of LSTM layers (default 2).
    """

    def __init__(
        self,
        device: str = "cpu",
        hidden_size: int = 64,
        num_layers: int = 2,
    ) -> None:
        import torch.nn as nn

        self.device = device
        self.hidden_size = hidden_size

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_head = nn.Linear(hidden_size, 128)

        self.lora_enabled: bool = False
        self._lora_A: "nn.Linear | None" = None
        self._lora_B: "nn.Linear | None" = None

    def enable_lora_mode(self) -> None:
        """Attach a low-rank LoRA correction to the output projection head.

        The correction is: ``forecast += lora_B(lora_A(last_hidden))``
        with rank 8, matching the spirit of LoRA (Hu et al., 2021).
        """
        import torch.nn as nn

        rank = 8
        self._lora_A = nn.Linear(self.hidden_size, rank, bias=False)
        self._lora_B = nn.Linear(rank, 128, bias=False)
        self.lora_enabled = True

    def forecast(self, context: np.ndarray, horizon: int = 128) -> np.ndarray:
        """Generate a point forecast from a context window.

        Args:
            context: 1-D array of z-scored price values, shape ``(context_len,)``.
            horizon: Number of steps to forecast (truncated to 128).

        Returns:
            1-D numpy array of shape ``(horizon,)`` in z-score space.
        """
        import torch

        ctx = (
            torch.tensor(context, dtype=torch.float32)
            .unsqueeze(0)   # (1, T)
            .unsqueeze(-1)  # (1, T, 1)
        )
        with torch.no_grad():
            out, _ = self.lstm(ctx)
            last_hidden = out[:, -1, :]               # (1, hidden_size)
            pred = self.output_head(last_hidden)      # (1, 128)
            if self.lora_enabled and self._lora_A is not None:
                lora_out = self._lora_B(self._lora_A(last_hidden))
                pred = pred + lora_out
        return pred.squeeze(0).numpy()[:horizon]

    def parameters(self) -> list:
        """Return all trainable parameter tensors."""
        params = list(self.lstm.parameters()) + list(self.output_head.parameters())
        if self.lora_enabled and self._lora_A is not None:
            params += list(self._lora_A.parameters()) + list(self._lora_B.parameters())
        return params

    def train_mode(self) -> None:
        """Switch all sub-modules to training mode."""
        self.lstm.train()
        self.output_head.train()
        if self.lora_enabled and self._lora_A is not None:
            self._lora_A.train()
            self._lora_B.train()

    def eval_mode(self) -> None:
        """Switch all sub-modules to evaluation mode."""
        self.lstm.eval()
        self.output_head.eval()
        if self.lora_enabled and self._lora_A is not None:
            self._lora_A.eval()
            self._lora_B.eval()

    def state_dict(self) -> dict:
        """Return serialisable state dict for checkpointing."""
        sd = {
            "lstm": self.lstm.state_dict(),
            "output_head": self.output_head.state_dict(),
        }
        if self.lora_enabled and self._lora_A is not None:
            sd["lora_A"] = self._lora_A.state_dict()
            sd["lora_B"] = self._lora_B.state_dict()
        return sd

    def load_state_dict(self, sd: dict) -> None:
        """Restore weights from a state dict produced by :meth:`state_dict`."""
        self.lstm.load_state_dict(sd["lstm"])
        self.output_head.load_state_dict(sd["output_head"])
        if "lora_A" in sd and self._lora_A is not None:
            self._lora_A.load_state_dict(sd["lora_A"])
            self._lora_B.load_state_dict(sd["lora_B"])


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


class TimesFMWrapper:
    """Wrapper around TimesFM 2.5 that supports LoRA fine-tuning.

    On construction only metadata is stored; call :meth:`load_base_model`
    to initialise the underlying model, then optionally :meth:`apply_lora`
    to attach LoRA adapters.

    Falls back to :class:`SurrogateTimesFM` when TimesFM weights are
    unavailable (e.g. no network access or GPU).

    Args:
        use_lora: Whether to apply LoRA after loading the base model.
        lora_rank: LoRA rank r (default 32).
        lora_alpha: LoRA scaling factor α (default 64).
        lora_dropout: Dropout probability applied inside LoRA layers (default 0.05).
        device: Torch device string (default ``'cpu'``).
        use_surrogate: If True, prefer the surrogate when TimesFM is unavailable
            rather than raising an exception (default True).
    """

    def __init__(
        self,
        use_lora: bool = False,
        lora_rank: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        device: str = "cpu",
        use_surrogate: bool = True,
    ) -> None:
        self.use_lora = use_lora
        self.use_surrogate = use_surrogate
        self.device = device
        self.lora_config = {
            "rank": lora_rank,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
        }
        self._model = None          # actual model or surrogate instance
        self._model_type: str = ""  # 'timesfm' | 'surrogate'
        self._is_trained: bool = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def load_base_model(self) -> None:
        """Load or initialise the base model.

        Attempts to load ``TimesFM_2p5_200M_torch`` from HuggingFace.
        On any failure (no weights, no network, no GPU) the wrapper falls
        back to :class:`SurrogateTimesFM` when ``use_surrogate=True``,
        otherwise the exception is re-raised.
        """
        try:
            from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

            self._model = TimesFM_2p5_200M_torch.from_pretrained(
                "google/timesfm-2.5-200m-pytorch"
            )
            # TimesFM 2.5 requires explicit compilation before inference.
            # max_context and max_horizon cover the default 512/128 window sizes.
            self._model.compile(
                ForecastConfig(max_context=512, max_horizon=128)
            )
            self._model_type = "timesfm"
        except Exception as exc:
            if not self.use_surrogate:
                raise
            warnings.warn(
                f"TimesFM unavailable ({exc}), using SurrogateTimesFM.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._model = SurrogateTimesFM(device=self.device)
            self._model_type = "surrogate"

    def apply_lora(self, target_modules: list[str] | None = None) -> None:
        """Attach LoRA adapters to the base model.

        For the surrogate this calls :meth:`SurrogateTimesFM.enable_lora_mode`.
        For the real TimesFM model the ``peft`` library's
        :class:`~peft.LoraConfig` is used.

        Args:
            target_modules: List of module name suffixes to target.  When
                ``None``, :meth:`_infer_target_modules` is used for TimesFM;
                the surrogate ignores this argument.
        """
        if self._model is None:
            raise RuntimeError("Call load_base_model() before apply_lora().")

        if self._model_type == "surrogate":
            self._model.enable_lora_mode()
        else:
            from peft import LoraConfig, get_peft_model

            if target_modules is None:
                target_modules = self._infer_target_modules()

            config = LoraConfig(
                r=self.lora_config["rank"],
                lora_alpha=self.lora_config["alpha"],
                lora_dropout=self.lora_config["dropout"],
                target_modules=target_modules,
                bias="none",
            )
            self._model = get_peft_model(self._model, config)

    def _infer_target_modules(self) -> list[str]:
        """Heuristically identify LoRA target modules from model architecture.

        Scans named modules for attention- and projection-related keywords
        and returns up to four unique leaf-level module names.

        Returns:
            List of module name suffixes suitable for ``peft.LoraConfig``.
        """
        keywords = {"query", "key", "value", "q_proj", "k_proj", "v_proj", "dense", "linear"}
        candidates: set[str] = set()
        for name, _ in self._model.named_modules():
            parts = name.split(".")
            if any(kw in parts[-1].lower() for kw in keywords):
                candidates.add(parts[-1])
        return list(candidates)[:4] if candidates else ["dense", "linear"]

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def forecast(self, context: np.ndarray, horizon: int = 128) -> np.ndarray:
        """Generate a point forecast for a single context window.

        Args:
            context: 1-D array of z-scored values, shape ``(context_len,)``.
            horizon: Number of steps to forecast (default 128).

        Returns:
            1-D numpy array of shape ``(horizon,)`` in z-score space.
        """
        if self._model is None:
            raise RuntimeError("Call load_base_model() before forecast().")

        if self._model_type == "surrogate":
            return self._model.forecast(context, horizon)

        # TimesFM 2.5 API: forecast(horizon, inputs) -> (point_np, quantiles_np)
        # `inputs` is a list of 1-D numpy arrays (variable-length context windows).
        point, _ = self._model.forecast(horizon=horizon, inputs=[context])
        # point has shape (1, horizon) — return the single batch entry
        return np.asarray(point[0])[:horizon]

    # ------------------------------------------------------------------
    # Access helpers
    # ------------------------------------------------------------------

    def get_pytorch_model(self):
        """Return the underlying PyTorch model for direct training access."""
        return self._model
