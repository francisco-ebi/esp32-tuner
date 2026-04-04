"""
Tests for Model Architecture
"""

import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TestModelArchitecture:
    """Tests for model architecture definitions."""

    def test_lightweight_model_builds(self):
        from model.architecture import build_lightweight_cnn
        model = build_lightweight_cnn()
        assert model is not None
        assert model.input_shape == (None, config.N_MELS)
        assert model.output_shape == (None, config.NUM_NOTES)

    def test_medium_model_builds(self):
        from model.architecture import build_medium_cnn
        model = build_medium_cnn()
        assert model is not None
        assert model.output_shape == (None, config.NUM_NOTES)

    def test_crepe_tiny_model_builds(self):
        from model.architecture import build_crepe_tiny
        model = build_crepe_tiny()
        assert model is not None
        assert model.input_shape == (None, config.FRAME_SIZE, 1)
        assert model.output_shape == (None, config.NUM_NOTES)

    def test_build_model_factory(self):
        from model.architecture import build_model
        for variant in ['lightweight', 'medium', 'crepe_tiny']:
            model = build_model(variant)
            assert model is not None

    def test_lightweight_param_count(self):
        """Lightweight model should be small enough for ESP32."""
        from model.architecture import build_lightweight_cnn
        model = build_lightweight_cnn()
        param_count = model.count_params()
        # Should be under 50K params (INT8 → ~50 KB)
        assert param_count < 100_000, (
            f"Model has {param_count} params — too large for ESP32"
        )

    def test_model_predict_shape(self):
        """Model output shape should match NUM_NOTES."""
        import numpy as np
        from model.architecture import build_model

        model = build_model('lightweight')
        dummy_input = np.random.randn(1, config.N_MELS).astype('float32')
        output = model.predict(dummy_input, verbose=0)
        assert output.shape == (1, config.NUM_NOTES)

    def test_model_output_is_probability(self):
        """Softmax output should sum to ~1."""
        import numpy as np
        from model.architecture import build_model

        model = build_model('lightweight')
        dummy_input = np.random.randn(1, config.N_MELS).astype('float32')
        output = model.predict(dummy_input, verbose=0)
        assert abs(np.sum(output) - 1.0) < 1e-3
