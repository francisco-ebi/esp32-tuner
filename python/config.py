"""
ESP32-S3-Box-3 Tuner — Global Configuration & Constants

All tuneable hyperparameters and constants live here so they can be
shared across data generation, training, inference, and the desktop app.
"""

import os
import math

# Force Keras 2 instead of Keras 3 for TF 2.16 TFLite compatibility
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# ──────────────────────────────────────────────
# Audio Parameters
# ──────────────────────────────────────────────
SAMPLE_RATE = 16_000          # Hz — matches ESP32 PDM sweet-spot
FRAME_SIZE = 1024             # samples per analysis window (64 ms @ 16 kHz)
HOP_SIZE = 512                # samples between consecutive frames (32 ms)
BIT_DEPTH = 16                # bits per sample
AUDIO_CHANNELS = 1            # mono

# ──────────────────────────────────────────────
# Musical Constants (12-TET Equal Temperament)
# ──────────────────────────────────────────────
A4_FREQ = 440.0               # Concert pitch reference (Hz)
SEMITONE_RATIO = 2 ** (1 / 12)  # ~1.05946

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F',
              'F#', 'G', 'G#', 'A', 'A#', 'B']

# Frequency range covered by the tuner (Focused heavily on Guitar/Bass/Uke)
MIN_FREQ = 41.2               # E1  — lowest Bass string
MAX_FREQ = 1397.0             # F6  — high E string, 24th fret
NUM_NOTES = 62                # E1 (MIDI 28) … F6 (MIDI 89)
MIDI_A4 = 69                  # MIDI note number for A4
MIDI_MIN = 28                 # E1
MIDI_MAX = 89                 # F6

# ──────────────────────────────────────────────
# Feature Extraction
# ──────────────────────────────────────────────
N_FFT = 1024                  # FFT size (same as FRAME_SIZE for simplicity)
N_MELS = 64                   # Number of Mel-frequency bins
MEL_FMIN = 27.5               # Lowest Mel band centre (Hz)
MEL_FMAX = 8000.0             # Highest Mel band centre (Hz)

# ──────────────────────────────────────────────
# Model / Training
# ──────────────────────────────────────────────
MODEL_INPUT_SHAPE = (N_MELS,)           # Single Mel frame
MODEL_NUM_CLASSES = NUM_NOTES           # 88 piano keys
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 10
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1

# ──────────────────────────────────────────────
# Quantization / Export
# ──────────────────────────────────────────────
TFLITE_MODEL_PATH = "tuner_model.tflite"
TFLITE_MODEL_C_PATH = "model_data.cc"

# ──────────────────────────────────────────────
# Synthetic Data Generation
# ──────────────────────────────────────────────
SYNTH_SAMPLES_PER_NOTE = 200           # samples per MIDI note
SYNTH_SNR_RANGE = (5, 40)             # dB — noise levels for augmentation
SYNTH_CENTS_RANGE = (-50, 50)         # random detuning range
SYNTH_WAVEFORMS = ['sine', 'sawtooth', 'triangle', 'square', 'pluck']

# ──────────────────────────────────────────────
# Tuner Display
# ──────────────────────────────────────────────
CENTS_IN_TUNE_THRESHOLD = 5.0         # |cents| < this → "in tune"
CENTS_CLOSE_THRESHOLD = 10.0          # |cents| < this → "close"
TUNER_UPDATE_HZ = 30                  # target UI refresh rate

# Tuner display colours (R, G, B)
COLOR_IN_TUNE = (0, 200, 80)          # green
COLOR_CLOSE = (255, 200, 0)           # yellow
COLOR_OFF = (220, 50, 50)             # red
COLOR_BG = (24, 24, 32)              # dark background
COLOR_TEXT = (240, 240, 245)          # near-white


# ──────────────────────────────────────────────
# Derived helpers (used across modules)
# ──────────────────────────────────────────────
def midi_to_freq(midi_note: int) -> float:
    """Convert a MIDI note number to frequency in Hz."""
    return A4_FREQ * (2 ** ((midi_note - MIDI_A4) / 12))


def freq_to_midi(freq: float) -> float:
    """Convert frequency in Hz to a (possibly fractional) MIDI note number."""
    if freq <= 0:
        return 0.0
    return 12 * math.log2(freq / A4_FREQ) + MIDI_A4


def midi_to_note_name(midi_note: int) -> str:
    """Return the note name + octave for a MIDI number, e.g. 'A4'."""
    name = NOTE_NAMES[midi_note % 12]
    octave = (midi_note // 12) - 1
    return f"{name}{octave}"


# Pre-compute a lookup table: MIDI note → frequency
NOTE_FREQUENCIES = {m: midi_to_freq(m) for m in range(MIDI_MIN, MIDI_MAX + 1)}
