"""
Feature Extraction

Computes spectral features from preprocessed audio frames:
  - STFT magnitude spectrum
  - Mel-spectrogram (primary feature for the lightweight model)
  - Log-Mel energy vector

Designed so that the Mel filterbank can be pre-computed once and reused,
matching the approach that will be used on the ESP32 with ESP-DSP.
"""

import numpy as np
from scipy.fft import rfft
from typing import Optional

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class MelFilterbank:
    """
    Pre-computed Mel-scale triangular filterbank.

    Compute once, then apply to every STFT frame via matrix multiply.
    On the ESP32 this matrix will be stored in flash as a constant.
    """

    def __init__(
        self,
        sr: int = config.SAMPLE_RATE,
        n_fft: int = config.N_FFT,
        n_mels: int = config.N_MELS,
        fmin: float = config.MEL_FMIN,
        fmax: float = config.MEL_FMAX,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax

        # Number of positive frequency bins in the RFFT output
        self.n_bins = n_fft // 2 + 1

        # Build the filterbank matrix: shape (n_mels, n_bins)
        self.filters = self._build_filterbank()

    @staticmethod
    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    @staticmethod
    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _build_filterbank(self) -> np.ndarray:
        """Construct triangular Mel filterbank matrix."""
        mel_min = self._hz_to_mel(self.fmin)
        mel_max = self._hz_to_mel(self.fmax)

        # Evenly spaced Mel points
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = np.array([self._mel_to_hz(m) for m in mel_points])

        # FFT bin frequencies
        fft_freqs = np.linspace(0, self.sr / 2, self.n_bins)

        filters = np.zeros((self.n_mels, self.n_bins), dtype=np.float32)

        for i in range(self.n_mels):
            f_low = hz_points[i]
            f_center = hz_points[i + 1]
            f_high = hz_points[i + 2]

            # Rising slope
            rising = (fft_freqs - f_low) / max(f_center - f_low, 1e-8)
            # Falling slope
            falling = (f_high - fft_freqs) / max(f_high - f_center, 1e-8)
            # Triangle
            filters[i] = np.maximum(0, np.minimum(rising, falling))

        return filters


# Module-level singleton filterbank (created on first import)
_default_filterbank: Optional[MelFilterbank] = None


def get_default_filterbank() -> MelFilterbank:
    """Return (or create) the default Mel filterbank."""
    global _default_filterbank
    if _default_filterbank is None:
        _default_filterbank = MelFilterbank()
    return _default_filterbank


def compute_stft(frame: np.ndarray, n_fft: int = config.N_FFT) -> np.ndarray:
    """
    Compute the magnitude spectrum of a single frame via real FFT.

    Args:
        frame: Preprocessed audio frame, shape (frame_size,).
        n_fft: FFT size (will zero-pad if frame is shorter).

    Returns:
        Magnitude spectrum, shape (n_fft // 2 + 1,), float32.
    """
    # Zero-pad if needed
    if len(frame) < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[:len(frame)] = frame
        frame = padded

    spectrum = rfft(frame, n=n_fft)
    magnitude = np.abs(spectrum).astype(np.float32)
    return magnitude


def compute_mel_spectrogram(
    frame: np.ndarray,
    filterbank: Optional[MelFilterbank] = None,
) -> np.ndarray:
    """
    Compute the Mel-spectrogram energy vector for a single frame.

    Args:
        frame: Preprocessed audio frame, shape (frame_size,).
        filterbank: MelFilterbank instance (uses default if None).

    Returns:
        Mel energy vector, shape (n_mels,), float32.
    """
    if filterbank is None:
        filterbank = get_default_filterbank()

    magnitude = compute_stft(frame, n_fft=filterbank.n_fft)
    mel_energies = filterbank.filters @ magnitude  # (n_mels,)
    return mel_energies


def compute_log_mel(
    frame: np.ndarray,
    filterbank: Optional[MelFilterbank] = None,
    floor: float = 1e-10,
) -> np.ndarray:
    """
    Compute log-Mel energy (dB-like) for a single frame.

    This is the recommended feature for the neural network input.

    Returns:
        Log-Mel vector, shape (n_mels,), float32.
    """
    mel = compute_mel_spectrogram(frame, filterbank)
    log_mel = np.log(np.maximum(mel, floor)).astype(np.float32)
    return log_mel


def extract_features(frame: np.ndarray,
                     feature_type: str = 'log_mel') -> np.ndarray:
    """
    High-level feature extraction entry point.

    Args:
        frame: Preprocessed audio frame.
        feature_type: 'log_mel', 'mel', 'stft', or 'raw'.

    Returns:
        Feature vector as numpy array.
    """
    if feature_type == 'log_mel':
        return compute_log_mel(frame)
    elif feature_type == 'mel':
        return compute_mel_spectrogram(frame)
    elif feature_type == 'stft':
        return compute_stft(frame)
    elif feature_type == 'raw':
        return frame.astype(np.float32)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
