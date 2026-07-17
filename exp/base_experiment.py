"""Base class and shared utilities for all five LoRA-TimesFM experiments."""

import datetime
import json
import os
import platform
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# JSON encoder that handles numpy / pandas types
# ---------------------------------------------------------------------------


class _NumpyEncoder(json.JSONEncoder):
    """Extend JSONEncoder to serialise numpy and pandas objects."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, pd.Timestamp):
            return str(obj)
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        if isinstance(obj, pd.Series):
            return obj.to_dict()
        return super().default(obj)


# ---------------------------------------------------------------------------
# Base experiment class
# ---------------------------------------------------------------------------


class BaseExperiment:
    """Shared scaffolding for experiment result persistence and metadata.

    Subclasses (or stand-alone experiment functions) call :meth:`save_raw_json`
    and :meth:`save_run_meta` to write results to ``output_dir``.

    Args:
        output_dir: Directory where JSON files and plots are written.
            Created if it does not exist.
        seed: Global random seed recorded in all run-meta files.
    """

    def __init__(self, output_dir: str = "results", seed: int = 42) -> None:
        self.output_dir = output_dir
        self.seed = seed
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def save_raw_json(self, data: dict, filename: str) -> str:
        """Serialise *data* to a JSON file inside ``output_dir``.

        Numpy arrays, scalars, and pandas objects are converted automatically.

        Args:
            data: Arbitrary dict (values may include numpy arrays / DataFrames).
            filename: Basename of the output file (e.g. ``'exp1_raw.json'``).

        Returns:
            Absolute path of the written file.
        """
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, cls=_NumpyEncoder, indent=2)
        return path

    def save_run_meta(self, meta: dict, filename: str) -> str:
        """Serialise run metadata to a JSON file inside ``output_dir``.

        Args:
            meta: Metadata dict (plain Python types expected but numpy
                types are also handled).
            filename: Basename of the output file.

        Returns:
            Absolute path of the written file.
        """
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, cls=_NumpyEncoder, indent=2)
        return path

    # ------------------------------------------------------------------
    # Metadata factory
    # ------------------------------------------------------------------

    def get_base_meta(self) -> dict:
        """Return a base metadata dict with hardware info and experimental constants.

        Returns:
            Dict containing:
                - ``'seed'``: random seed
                - ``'python_version'``: full Python version string
                - ``'torch_version'``: installed PyTorch version
                - ``'cuda_available'``: bool
                - ``'platform'``: OS description
                - ``'timestamp'``: ISO-8601 timestamp of the call
                - Various methodological constants as documented in AGENTS.md
        """
        import torch

        return {
            "seed": self.seed,
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "platform": platform.platform(),
            "timestamp": datetime.datetime.now().isoformat(),
            # Methodological constants (documented in AGENTS.md)
            "tie_handling": "strict_greater_than",
            "directional_loss_assumption": "BCE_on_horizon_endpoint_direction",
            "bootstrap_block_size_rule": "max(1, int(T^(1/3)))",
            "bootstrap_n_iterations": 1000,
            "mcnemar_mode": "exact_when_discordant_lt_25_else_continuity_corrected",
            "dm_hac_lag_rule": "min(h-1, floor(1.5 * T^(1/3)))",
            "normalization": "log_price_zscore_leakage_free",
            "fold_date_semantics": "half_open_intervals",
        }
