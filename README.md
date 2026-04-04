# ESP32-S3-Box-3 Chromatic Tuner

A neural-network-based chromatic instrument tuner that runs entirely on-device
on an **ESP32-S3-Box-3**, with a Python prototype for development and validation.

## Architecture

```
Microphone → Preprocessing → Mel-Spectrogram → Neural Network → Note + Cents → Display
   (PDM)      (HP filter,      (FFT + Mel        (88-class       (freq→note     (LVGL
               windowing)       filterbank)       classification)  mapping)       gauge)
```

## Project Structure

```
esp32-tuner/
├── python/                    ← Phase 1: Python prototype
│   ├── config.py              # All constants & hyperparameters
│   ├── data/
│   │   └── generate_synthetic.py   # Synthetic training data
│   ├── features/
│   │   ├── audio_capture.py   # Real-time microphone input
│   │   ├── preprocessing.py   # Windowing, normalization
│   │   └── feature_extraction.py   # STFT, Mel-spectrogram
│   ├── model/
│   │   ├── architecture.py    # Model definitions (3 variants)
│   │   ├── train.py           # Training pipeline
│   │   ├── evaluate.py        # Metrics & benchmarks
│   │   └── export.py          # TFLite conversion + quantization
│   ├── tuner/
│   │   ├── pitch_detector.py  # NN, YIN, and Hybrid detectors
│   │   ├── note_mapper.py     # Frequency → Note mapping
│   │   └── tuner_app.py       # Desktop GUI (Pygame)
│   └── tests/
│       ├── test_features.py
│       ├── test_model.py
│       └── test_tuner.py
├── firmware/                  ← Phase 2: C++ ESP-IDF (future)
└── README.md
```

## Quick Start

### 1. Setup

```bash
cd python
pip install -r requirements.txt
```

### 2. Generate Training Data

```bash
python data/generate_synthetic.py
```

### 3. Train the Model

```bash
# Lightweight model (recommended, ~40 KB quantized)
python model/train.py --variant lightweight --epochs 100

# Medium model (~80 KB quantized)
python model/train.py --variant medium --epochs 100
```

### 4. Export to TFLite

```bash
python model/export.py \
  --model saved_models/lightweight_final.keras \
  --export-c \
  --validate
```

### 5. Run the Tuner

```bash
# With trained model (NN mode)
python tuner/tuner_app.py --model saved_models/lightweight_int8.tflite

# DSP-only mode (no model needed)
python tuner/tuner_app.py --mode yin

# Hybrid mode (NN + YIN for sub-cent precision)
python tuner/tuner_app.py --mode hybrid --model saved_models/lightweight_int8.tflite

# Custom A4 reference
python tuner/tuner_app.py --mode yin --a4 432
```

### 6. Run Tests

```bash
pytest tests/ -v
```

## Model Variants

| Variant | Input | Params | INT8 Size | Notes |
|---------|-------|--------|-----------|-------|
| `lightweight` | Mel (64) | ~20K | ~40 KB | Recommended for ESP32 |
| `medium` | Mel (64) | ~50K | ~80 KB | Better accuracy |
| `crepe_tiny` | Raw (1024) | ~60K | ~125 KB | Waveform-based baseline |

## Detection Modes

| Mode | Description | Pros | Cons |
|------|-------------|------|------|
| `nn` | Neural network only | Noise robust | Integer note precision |
| `yin` | YIN autocorrelation | Sub-cent precision | Noise sensitive |
| `hybrid` | NN coarse + YIN fine | Best of both | Higher latency |

## Target Hardware

**ESP32-S3-Box-3** — Dual-core 240 MHz, 512 KB SRAM, 16 MB PSRAM,
2.4" TFT LCD (320×240), dual PDM microphones, capacitive touch.

## License

MIT
