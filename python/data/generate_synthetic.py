"""
Synthetic Training Data Generator

Generates labeled audio frames for training the pitch detection model.
Each sample is a short audio segment at a known fundamental frequency,
with various waveform types, harmonic content, noise levels, and detuning.
"""

import os
import sys
import numpy as np
from typing import Optional

# Add parent to path so we can import config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _sine_wave(freq: float, duration_samples: int, sr: int) -> np.ndarray:
    """Pure sine wave."""
    t = np.arange(duration_samples) / sr
    return np.sin(2 * np.pi * freq * t)


def _sawtooth_wave(freq: float, duration_samples: int, sr: int,
                   n_harmonics: int = 15) -> np.ndarray:
    """Sawtooth via additive synthesis (band-limited)."""
    t = np.arange(duration_samples) / sr
    signal = np.zeros(duration_samples)
    for k in range(1, n_harmonics + 1):
        harmonic_freq = k * freq
        if harmonic_freq >= sr / 2:
            break
        signal += ((-1) ** (k + 1)) * np.sin(2 * np.pi * harmonic_freq * t) / k
    return signal * (2 / np.pi)


def _triangle_wave(freq: float, duration_samples: int, sr: int,
                   n_harmonics: int = 15) -> np.ndarray:
    """Triangle via additive synthesis (band-limited)."""
    t = np.arange(duration_samples) / sr
    signal = np.zeros(duration_samples)
    for k in range(n_harmonics):
        n = 2 * k + 1  # odd harmonics only
        harmonic_freq = n * freq
        if harmonic_freq >= sr / 2:
            break
        signal += ((-1) ** k) * np.sin(2 * np.pi * harmonic_freq * t) / (n ** 2)
    return signal * (8 / (np.pi ** 2))


def _square_wave(freq: float, duration_samples: int, sr: int,
                 n_harmonics: int = 15) -> np.ndarray:
    """Square wave via additive synthesis (band-limited)."""
    t = np.arange(duration_samples) / sr
    signal = np.zeros(duration_samples)
    for k in range(n_harmonics):
        n = 2 * k + 1  # odd harmonics only
        harmonic_freq = n * freq
        if harmonic_freq >= sr / 2:
            break
        signal += np.sin(2 * np.pi * harmonic_freq * t) / n
    return signal * (4 / np.pi)


def _pluck_wave(freq: float, duration_samples: int, sr: int,
                n_harmonics: int = 10) -> np.ndarray:
    """Simulated plucked string: harmonics with exponential decay envelope."""
    t = np.arange(duration_samples) / sr
    duration_sec = duration_samples / sr
    signal = np.zeros(duration_samples)

    for k in range(1, n_harmonics + 1):
        harmonic_freq = k * freq
        if harmonic_freq >= sr / 2:
            break
        # Higher harmonics decay faster
        decay = np.exp(-k * 3.0 * t / duration_sec)
        amplitude = 1.0 / (k ** 0.7)  # naturally roll off
        signal += amplitude * decay * np.sin(2 * np.pi * harmonic_freq * t)

    # Overall attack envelope
    attack_samples = min(int(0.005 * sr), duration_samples)  # 5 ms attack
    if attack_samples > 0:
        signal[:attack_samples] *= np.linspace(0, 1, attack_samples)

    return signal


WAVEFORM_GENERATORS = {
    'sine': _sine_wave,
    'sawtooth': _sawtooth_wave,
    'triangle': _triangle_wave,
    'square': _square_wave,
    'pluck': _pluck_wave,
}


def generate_tone(freq: float,
                  waveform: str = 'sine',
                  duration_samples: int = config.FRAME_SIZE,
                  sr: int = config.SAMPLE_RATE,
                  snr_db: Optional[float] = None,
                  amplitude: float = 1.0) -> np.ndarray:
    """
    Generate a single audio frame at the given frequency.

    Args:
        freq: Fundamental frequency in Hz.
        waveform: One of 'sine', 'sawtooth', 'triangle', 'square', 'pluck'.
        duration_samples: Number of samples to generate.
        sr: Sample rate.
        snr_db: If provided, add white noise at this SNR level.
        amplitude: Peak amplitude scaling.

    Returns:
        numpy array of shape (duration_samples,), float32, normalized.
    """
    gen = WAVEFORM_GENERATORS.get(waveform, _sine_wave)
    signal = gen(freq, duration_samples, sr).astype(np.float32)

    # Normalize to [-1, 1]
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak

    # Scale amplitude
    signal *= amplitude

    # Add noise if requested
    if snr_db is not None:
        signal = _add_noise(signal, snr_db)

    return signal


def _add_noise(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """Add white Gaussian noise at the specified SNR."""
    signal_power = np.mean(signal ** 2)
    if signal_power == 0:
        return signal
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)).astype(np.float32) * np.sqrt(noise_power)
    return signal + noise


def generate_dataset(
    samples_per_note: int = config.SYNTH_SAMPLES_PER_NOTE,
    waveforms: list[str] = config.SYNTH_WAVEFORMS,
    snr_range: tuple[float, float] = config.SYNTH_SNR_RANGE,
    cents_range: tuple[float, float] = config.SYNTH_CENTS_RANGE,
    frame_size: int = config.FRAME_SIZE,
    sr: int = config.SAMPLE_RATE,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a full synthetic dataset for training.

    Returns:
        audio_frames: (N, frame_size) float32 array of raw audio frames.
        midi_labels:  (N,) int32 array of MIDI note numbers (21–108).
        freq_labels:  (N,) float32 array of exact frequencies (with detuning).
    """
    rng = np.random.RandomState(seed)

    total = samples_per_note * config.NUM_NOTES
    audio_frames = np.zeros((total, frame_size), dtype=np.float32)
    midi_labels = np.zeros(total, dtype=np.int32)
    freq_labels = np.zeros(total, dtype=np.float32)

    idx = 0
    for midi_note in range(config.MIDI_MIN, config.MIDI_MAX + 1):
        base_freq = config.midi_to_freq(midi_note)

        for _ in range(samples_per_note):
            # Random detuning in cents
            cents_offset = rng.uniform(cents_range[0], cents_range[1])
            detuned_freq = base_freq * (2 ** (cents_offset / 1200))

            # Random waveform
            waveform = rng.choice(waveforms)

            # Random SNR (or clean with 30% probability)
            if rng.random() < 0.3:
                snr = None  # clean
            else:
                snr = rng.uniform(snr_range[0], snr_range[1])

            # Random amplitude
            amplitude = rng.uniform(0.3, 1.0)

            # Generate
            frame = generate_tone(
                freq=detuned_freq,
                waveform=waveform,
                duration_samples=frame_size,
                sr=sr,
                snr_db=snr,
                amplitude=amplitude,
            )

            audio_frames[idx] = frame
            midi_labels[idx] = midi_note
            freq_labels[idx] = detuned_freq
            idx += 1

    # Shuffle
    perm = rng.permutation(total)
    return audio_frames[perm], midi_labels[perm], freq_labels[perm]


if __name__ == '__main__':
    print("Generating synthetic dataset...")
    audio, midi, freqs = generate_dataset()
    print(f"  Samples:  {audio.shape[0]}")
    print(f"  Frame size: {audio.shape[1]}")
    print(f"  MIDI range: {midi.min()} – {midi.max()}")
    print(f"  Freq range: {freqs.min():.1f} – {freqs.max():.1f} Hz")

    # Save to disk
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generated')
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'audio_frames.npy'), audio)
    np.save(os.path.join(out_dir, 'midi_labels.npy'), midi)
    np.save(os.path.join(out_dir, 'freq_labels.npy'), freqs)
    print(f"  Saved to {out_dir}/")
