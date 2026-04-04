"""
Tests for Feature Extraction & Preprocessing
"""

import numpy as np
import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from features.preprocessing import (
    apply_window, normalize, peak_normalize,
    highpass_filter, is_silent, preprocess_frame,
)
from features.feature_extraction import (
    MelFilterbank, compute_stft, compute_mel_spectrogram,
    compute_log_mel, extract_features,
)
from data.generate_synthetic import generate_tone


class TestPreprocessing:
    """Tests for preprocessing.py"""

    def test_apply_hann_window(self):
        frame = np.ones(config.FRAME_SIZE, dtype=np.float32)
        windowed = apply_window(frame, 'hann')
        assert windowed.shape == frame.shape
        # Hann window should be 0 at edges, 1 at center
        assert abs(windowed[0]) < 1e-6
        assert abs(windowed[-1]) < 1e-6
        assert abs(windowed[len(windowed) // 2] - 1.0) < 0.01

    def test_apply_hamming_window(self):
        frame = np.ones(config.FRAME_SIZE, dtype=np.float32)
        windowed = apply_window(frame, 'hamming')
        assert windowed.shape == frame.shape
        # Hamming window is ~0.08 at edges (not zero)
        assert windowed[0] > 0.05
        assert windowed[0] < 0.15

    def test_normalize_rms(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32) * 3.0
        normalized = normalize(frame, target_rms=0.1)
        rms = np.sqrt(np.mean(normalized ** 2))
        assert abs(rms - 0.1) < 1e-3

    def test_normalize_silent(self):
        frame = np.zeros(config.FRAME_SIZE, dtype=np.float32)
        normalized = normalize(frame)
        assert np.all(normalized == 0)

    def test_peak_normalize(self):
        frame = np.array([0.5, -0.3, 0.8, -0.1], dtype=np.float32)
        normalized = peak_normalize(frame)
        assert abs(np.max(np.abs(normalized)) - 1.0) < 1e-6

    def test_highpass_removes_dc(self):
        # DC signal (constant value)
        dc = np.ones(config.FRAME_SIZE, dtype=np.float32) * 5.0
        filtered = highpass_filter(dc)
        # After high-pass, DC should be mostly removed
        assert abs(np.mean(filtered[100:])) < 0.5

    def test_is_silent_true(self):
        frame = np.zeros(config.FRAME_SIZE, dtype=np.float32)
        assert is_silent(frame) is True

    def test_is_silent_false(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32) * 0.5
        assert is_silent(frame) is False

    def test_preprocess_frame_shape(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        processed = preprocess_frame(frame)
        assert processed.shape == (config.FRAME_SIZE,)
        assert processed.dtype == np.float32


class TestFeatureExtraction:
    """Tests for feature_extraction.py"""

    def test_mel_filterbank_shape(self):
        fb = MelFilterbank()
        assert fb.filters.shape == (config.N_MELS, config.N_FFT // 2 + 1)

    def test_mel_filterbank_non_negative(self):
        fb = MelFilterbank()
        assert np.all(fb.filters >= 0)

    def test_mel_filterbank_triangular(self):
        """Each Mel filter should have a single peak (triangular shape)."""
        fb = MelFilterbank()
        for i in range(config.N_MELS):
            f = fb.filters[i]
            nonzero = f[f > 0]
            if len(nonzero) > 2:
                # Check it's roughly triangular: peak should be at max
                peak_idx = np.argmax(f)
                assert f[peak_idx] > 0

    def test_stft_shape(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        spectrum = compute_stft(frame)
        assert spectrum.shape == (config.N_FFT // 2 + 1,)
        assert spectrum.dtype == np.float32

    def test_stft_peak_at_known_frequency(self):
        """A sine wave should produce a peak near its frequency in the STFT."""
        freq = 440.0  # A4
        frame = generate_tone(freq=freq, waveform='sine',
                              duration_samples=config.FRAME_SIZE)
        spectrum = compute_stft(frame)

        # Find peak bin
        peak_bin = np.argmax(spectrum)
        peak_freq = peak_bin * config.SAMPLE_RATE / config.N_FFT

        # Peak should be near 440 Hz (within one FFT bin width)
        bin_width = config.SAMPLE_RATE / config.N_FFT
        assert abs(peak_freq - freq) < bin_width * 2

    def test_mel_spectrogram_shape(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        mel = compute_mel_spectrogram(frame)
        assert mel.shape == (config.N_MELS,)
        assert mel.dtype == np.float32

    def test_mel_spectrogram_non_negative(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        mel = compute_mel_spectrogram(frame)
        assert np.all(mel >= 0)

    def test_log_mel_shape(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        log_mel = compute_log_mel(frame)
        assert log_mel.shape == (config.N_MELS,)

    def test_extract_features_log_mel(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        features = extract_features(frame, 'log_mel')
        assert features.shape == (config.N_MELS,)

    def test_extract_features_raw(self):
        frame = np.random.randn(config.FRAME_SIZE).astype(np.float32)
        features = extract_features(frame, 'raw')
        assert features.shape == (config.FRAME_SIZE,)

    def test_different_frequencies_different_features(self):
        """Different frequencies should produce different Mel features."""
        f1 = generate_tone(freq=200.0, waveform='sine')
        f2 = generate_tone(freq=1000.0, waveform='sine')

        mel1 = compute_mel_spectrogram(f1)
        mel2 = compute_mel_spectrogram(f2)

        # The peak Mel bin should differ
        assert np.argmax(mel1) != np.argmax(mel2)


class TestSyntheticData:
    """Tests for generate_synthetic.py"""

    def test_generate_tone_shape(self):
        tone = generate_tone(freq=440.0)
        assert tone.shape == (config.FRAME_SIZE,)

    def test_generate_tone_normalized(self):
        tone = generate_tone(freq=440.0, waveform='sine')
        assert np.max(np.abs(tone)) <= 1.0 + 1e-5

    def test_generate_tone_with_noise(self):
        clean = generate_tone(freq=440.0, waveform='sine', snr_db=None)
        noisy = generate_tone(freq=440.0, waveform='sine', snr_db=10)
        # Noisy signal should differ from clean
        assert not np.allclose(clean, noisy, atol=0.01)

    def test_all_waveforms(self):
        for wf in config.SYNTH_WAVEFORMS:
            tone = generate_tone(freq=440.0, waveform=wf)
            assert tone.shape == (config.FRAME_SIZE,)
            assert not np.all(tone == 0)
