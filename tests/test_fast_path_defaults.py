# -*- coding: utf-8 -*-
"""Fast-path defaults and model registry coverage."""

import inspect

import pytest

import burstkin
from burstkin.fast_predict import _HEAD_ALIASES, _MODEL_SPECS
from burstkin.models import sckModel

PUBLIC_NAMES = ("BP3R", "NB2D")


def test_predict_defaults_to_fast_path():
    assert burstkin.DEFAULT_USE_FAST is True
    default = inspect.signature(burstkin.predict).parameters["use_fast"].default
    assert default is True


def test_train_defaults_to_nb2d():
    from burstkin.train import DEFAULT_MODEL_NAME
    assert DEFAULT_MODEL_NAME == "NB2D"


def test_all_paper_models_are_registered():
    expected = {
        "BetaPoissonPredictor3", "DirectBurstPredictor3",
        "RatioBurstPredictor3", "DirectNegativeBinomialPredictor2",
        "NB2RDirectPredictor",
    }
    assert set(_MODEL_SPECS) == expected
    assert _HEAD_ALIASES["bp3k"] == _MODEL_SPECS["BetaPoissonPredictor3"][0]
    assert _HEAD_ALIASES["bp3r"] == _MODEL_SPECS["RatioBurstPredictor3"][0]
    assert _HEAD_ALIASES["nb2r"] == _MODEL_SPECS["NB2RDirectPredictor"][0]


def test_only_public_model_names_are_accepted():
    for name in PUBLIC_NAMES:
        assert sckModel(name=name, input_dim=31).name == name
    for legacy in ("BP3K", "BP3D", "NB2R", "BP3", "ZBP3", "ZBP3D",
                   "NB2", "ZNB2", "ZNB2D"):
        with pytest.raises(ValueError):
            sckModel(name=legacy, input_dim=31)
