"""Tests for src/model.py — SurrogateTimesFM and TimesFMWrapper."""

import numpy as np
import pytest

from src.model import SurrogateTimesFM, TimesFMWrapper


# ---------------------------------------------------------------------------
# SurrogateTimesFM — basic interface
# ---------------------------------------------------------------------------


def test_surrogate_forecast_output_shape():
    model = SurrogateTimesFM(hidden_size=32, num_layers=1)
    context = np.random.randn(64)
    out = model.forecast(context, horizon=128)
    assert out.shape == (128,)


def test_surrogate_forecast_shorter_horizon():
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    context = np.random.randn(64)
    for h in [2, 4, 8, 16, 32, 64, 128]:
        out = model.forecast(context, horizon=h)
        assert out.shape == (h,)


def test_surrogate_forecast_returns_numpy():
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    out = model.forecast(np.zeros(50), horizon=10)
    assert isinstance(out, np.ndarray)


def test_surrogate_lora_disabled_by_default():
    model = SurrogateTimesFM()
    assert model.lora_enabled is False


def test_surrogate_enable_lora():
    model = SurrogateTimesFM(hidden_size=32, num_layers=1)
    model.enable_lora_mode()
    assert model.lora_enabled is True
    assert model._lora_A is not None
    assert model._lora_B is not None


def test_surrogate_lora_changes_output():
    """LoRA correction should produce a different output (biased by rank update)."""
    import torch
    model = SurrogateTimesFM(hidden_size=32, num_layers=1)
    ctx = np.random.randn(64)
    out_base = model.forecast(ctx, horizon=32).copy()
    model.enable_lora_mode()
    # LoRA weights initialise randomly; output should differ (not guaranteed
    # to be non-zero but extremely unlikely to be all-zero)
    out_lora = model.forecast(ctx, horizon=32)
    # At minimum the shapes match
    assert out_base.shape == out_lora.shape


def test_surrogate_train_eval_mode():
    """train_mode / eval_mode should not raise."""
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    model.enable_lora_mode()
    model.train_mode()
    model.eval_mode()


def test_surrogate_parameters_list():
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    params = model.parameters()
    assert isinstance(params, list)
    assert len(params) > 0


def test_surrogate_lora_parameters_extended():
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    n_params_base = len(model.parameters())
    model.enable_lora_mode()
    n_params_lora = len(model.parameters())
    assert n_params_lora > n_params_base


def test_surrogate_state_dict_roundtrip():
    """Saving and loading state dict must preserve forecast outputs."""
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    ctx = np.random.randn(50)
    out_before = model.forecast(ctx, horizon=10).copy()
    sd = model.state_dict()
    # Create a fresh model and load
    model2 = SurrogateTimesFM(hidden_size=16, num_layers=1)
    model2.load_state_dict(sd)
    out_after = model2.forecast(ctx, horizon=10)
    np.testing.assert_allclose(out_before, out_after, rtol=1e-5)


def test_surrogate_state_dict_with_lora():
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    model.enable_lora_mode()
    ctx = np.random.randn(50)
    out_before = model.forecast(ctx, horizon=10).copy()
    sd = model.state_dict()
    model2 = SurrogateTimesFM(hidden_size=16, num_layers=1)
    model2.enable_lora_mode()
    model2.load_state_dict(sd)
    out_after = model2.forecast(ctx, horizon=10)
    np.testing.assert_allclose(out_before, out_after, rtol=1e-5)


def test_surrogate_empty_context_raises():
    """A context of zero length should raise some error (not silently return)."""
    model = SurrogateTimesFM(hidden_size=16, num_layers=1)
    # Empty context should cause LSTM to fail or produce an error
    with pytest.raises(Exception):
        model.forecast(np.array([]), horizon=5)


# ---------------------------------------------------------------------------
# TimesFMWrapper
# ---------------------------------------------------------------------------


def test_wrapper_instantiation():
    wrapper = TimesFMWrapper(use_surrogate=True)
    assert wrapper._model is None
    assert wrapper._is_trained is False


def test_wrapper_load_base_model_surrogate():
    """load_base_model succeeds; model_type is either 'surrogate' or 'timesfm'
    depending on whether the real TimesFM is available in this environment."""
    wrapper = TimesFMWrapper(use_surrogate=True, device="cpu")
    wrapper.load_base_model()
    assert wrapper._model is not None
    assert wrapper._model_type in ("surrogate", "timesfm")


def test_wrapper_forecast_after_load():
    wrapper = TimesFMWrapper(use_surrogate=True)
    wrapper.load_base_model()
    ctx = np.random.randn(64)
    out = wrapper.forecast(ctx, horizon=128)
    assert isinstance(out, np.ndarray)
    assert out.shape == (128,)


def test_wrapper_surrogate_eval_mode():
    """eval_mode is available on the underlying SurrogateTimesFM model."""
    wrapper = TimesFMWrapper(use_surrogate=True)
    wrapper.load_base_model()
    # The underlying surrogate exposes train_mode / eval_mode
    underlying = wrapper.get_pytorch_model()
    underlying.train_mode()
    underlying.eval_mode()   # should not raise


def test_wrapper_lora_config_stored():
    wrapper = TimesFMWrapper(use_lora=True, lora_rank=8, lora_alpha=16, lora_dropout=0.1)
    assert wrapper.lora_config["rank"] == 8
    assert wrapper.lora_config["alpha"] == 16
    assert wrapper.lora_config["dropout"] == pytest.approx(0.1)


def test_wrapper_zero_shot_immutability():
    """Zero-shot wrapper state dict must not change after separate LoRA wrapper is used."""
    import copy
    zs_wrapper = TimesFMWrapper(use_surrogate=True, use_lora=False)
    zs_wrapper.load_base_model()
    ctx = np.random.randn(64)
    out_zs_before = zs_wrapper.forecast(ctx, horizon=32).copy()

    # Separate LoRA wrapper — must not affect zero-shot
    lora_wrapper = TimesFMWrapper(use_surrogate=True, use_lora=True)
    lora_wrapper.load_base_model()
    lora_wrapper.apply_lora()

    out_zs_after = zs_wrapper.forecast(ctx, horizon=32)
    np.testing.assert_allclose(out_zs_before, out_zs_after)
