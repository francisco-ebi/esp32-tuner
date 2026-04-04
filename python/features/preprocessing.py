"""
Audio Preprocessing

Windowing, normalization, and signal conditioning applied to raw audio
frames before feature extraction. Mirrors the preprocessing that will
run on the ESP32 (simple ops only — no heavy library dependencies).
"""

import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def apply_window(frame: np.ndarray,
                 window_type: str = 'hann') -> np.ndarray:
    """
    Apply a window function to an audio frame.

    Args:
        frame: 1-D float array of audio samples.
        window_type: 'hann', 'hamming', or 'none'.

    Returns:
        Windowed frame (same shape).
    """
    if window_type == 'hann':
        window = np.hanning(len(frame)).astype(np.float32)
    elif window_type == 'hamming':
        window = np.hamming(len(frame)).astype(np.float32)
    elif window_type == 'none':
        return frame
    else:
        raise ValueError(f"Unknown window type: {window_type}")
    return frame * window


def normalize(frame: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """
    RMS normalization: scale the frame so that its RMS equals target_rms.

    If the frame is silent (RMS ≈ 0), return zeros.
    """
    rms = np.sqrt(np.mean(frame ** 2))
    if rms < 1e-8:
        return np.zeros_like(frame)
    return frame * (target_rms / rms)


def peak_normalize(frame: np.ndarray) -> np.ndarray:
    """Normalize peak amplitude to [-1, 1]."""
    peak = np.max(np.abs(frame))
    if peak < 1e-8:
        return np.zeros_like(frame)
    return frame / peak


def highpass_filter(frame: np.ndarray,
                    cutoff_hz: float = 20.0,
                    sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """
    Simple first-order IIR high-pass filter to remove DC offset and
    very-low-frequency rumble.

    Implements: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    """
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)

    out = np.zeros_like(frame)
    out[0] = frame[0]
    for i in range(1, len(frame)):
        out[i] = alpha * (out[i - 1] + frame[i] - frame[i - 1])
    return out


def is_silent(frame: np.ndarray, threshold_rms: float = 0.005) -> bool:
    """Check if a frame is effectively silent."""
    return np.sqrt(np.mean(frame ** 2)) < threshold_rms


def preprocess_frame(frame: np.ndarray,
                     apply_highpass: bool = True,
                     window_type: str = 'hann',
                     normalize_mode: str = 'rms') -> np.ndarray:
    """
    Full preprocessing pipeline for a single audio frame.

    Args:
        frame: Raw audio frame, shape (frame_size,).
        apply_highpass: Whether to apply DC-removal high-pass filter.
        window_type: Window function to apply.
        normalize_mode: 'rms', 'peak', or 'none'.

    Returns:
        Preprocessed frame, same shape.
    """
    x = frame.astype(np.float32)

    # 1. High-pass filter (remove DC)
    if apply_highpass:
        x = highpass_filter(x)

    # 2. Normalize
    if normalize_mode == 'rms':
        x = normalize(x)
    elif normalize_mode == 'peak':
        x = peak_normalize(x)

    # 3. Window
    x = apply_window(x, window_type)

    return x
