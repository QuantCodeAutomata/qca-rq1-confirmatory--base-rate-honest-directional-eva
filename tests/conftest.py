"""
Shared pytest configuration.

Patches the real TimesFM's ``from_pretrained`` to raise immediately so every
``TimesFMWrapper.load_base_model()`` call in the test suite falls through to
the fast ``SurrogateTimesFM`` fallback.  This avoids downloading a 200 M
parameter checkpoint and running expensive JIT compilation during CI.
"""

import sys
from unittest.mock import MagicMock, patch

import pytest


def _timesfm_stub():
    """Return a stub module that makes TimesFM_2p5_200M_torch.from_pretrained raise."""
    stub = MagicMock(name="timesfm_stub")
    stub.TimesFM_2p5_200M_torch.from_pretrained.side_effect = RuntimeError(
        "TimesFM real model blocked in tests — surrogate is used instead."
    )
    stub.ForecastConfig = MagicMock(name="ForecastConfig")
    return stub


@pytest.fixture(autouse=True, scope="session")
def patch_timesfm():
    """Session-scoped autouse fixture: replace the 'timesfm' module entry in
    sys.modules so that any ``from timesfm import ...`` inside
    ``TimesFMWrapper.load_base_model`` receives the stub and immediately raises,
    causing the wrapper to fall back to ``SurrogateTimesFM``."""
    stub = _timesfm_stub()
    with patch.dict(sys.modules, {"timesfm": stub}):
        yield
