"""
Model Evaluation

Detailed evaluation of a trained model:
  - Per-note accuracy
  - Cents error distribution
  - Confusion matrix
  - Noise robustness analysis

Usage:
    python evaluate.py --model ../saved_models/lightweight_final.keras
    python evaluate.py --model ../saved_models/tuner_model.tflite  # TFLite
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from model.train import prepare_dataset
from features.preprocessing import preprocess_frame
from features.feature_extraction import extract_features
from data.generate_synthetic import generate_tone


def load_model(model_path: str):
    """Load a Keras or TFLite model."""
    if model_path.endswith('.tflite'):
        return _load_tflite_model(model_path)
    else:
        import tensorflow as tf
        return tf.keras.models.load_model(model_path)


def _load_tflite_model(path: str):
    """Return a lightweight wrapper for TFLite inference."""
    import tensorflow as tf

    class TFLiteModel:
        def __init__(self, tflite_path):
            self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

        def predict(self, X, verbose=0):
            results = []
            for i in range(len(X)):
                input_data = np.expand_dims(X[i], axis=0).astype(
                    self.input_details[0]['dtype']
                )
                self.interpreter.set_tensor(
                    self.input_details[0]['index'], input_data
                )
                self.interpreter.invoke()
                output = self.interpreter.get_tensor(
                    self.output_details[0]['index']
                )
                results.append(output[0])
            return np.array(results)

    return TFLiteModel(path)


def evaluate_accuracy(model, X_test, y_test) -> dict:
    """
    Compute overall and per-semitone-error accuracy.

    Returns dict with metrics.
    """
    predictions = model.predict(X_test, verbose=0)
    pred_classes = np.argmax(predictions, axis=-1)

    # Overall accuracy
    correct = (pred_classes == y_test)
    accuracy = np.mean(correct)

    # Error in semitones
    semitone_errors = np.abs(pred_classes.astype(int) - y_test.astype(int))

    # Accuracy at different tolerances
    acc_exact = np.mean(semitone_errors == 0)
    acc_1_semi = np.mean(semitone_errors <= 1)
    acc_2_semi = np.mean(semitone_errors <= 2)

    # Per-note accuracy
    per_note_acc = {}
    for note_idx in range(config.NUM_NOTES):
        mask = y_test == note_idx
        if np.sum(mask) > 0:
            note_acc = np.mean(pred_classes[mask] == note_idx)
            midi = note_idx + config.MIDI_MIN
            per_note_acc[config.midi_to_note_name(midi)] = note_acc

    results = {
        'accuracy': accuracy,
        'accuracy_exact': acc_exact,
        'accuracy_1_semitone': acc_1_semi,
        'accuracy_2_semitone': acc_2_semi,
        'mean_semitone_error': np.mean(semitone_errors),
        'max_semitone_error': np.max(semitone_errors),
        'per_note_accuracy': per_note_acc,
    }

    return results


def evaluate_noise_robustness(model, snr_levels=None) -> dict:
    """
    Test model accuracy at various noise levels.
    """
    if snr_levels is None:
        snr_levels = [5, 10, 15, 20, 30, 40, None]  # None = clean

    results = {}

    for snr in snr_levels:
        correct = 0
        total = 0

        for midi_note in range(config.MIDI_MIN, config.MIDI_MAX + 1):
            freq = config.midi_to_freq(midi_note)
            for waveform in ['sine', 'pluck', 'sawtooth']:
                frame = generate_tone(
                    freq=freq,
                    waveform=waveform,
                    snr_db=snr,
                )
                processed = preprocess_frame(frame)
                features = extract_features(processed, feature_type='log_mel')
                features = features[np.newaxis, :]  # batch dim

                pred = model.predict(features, verbose=0)
                pred_class = np.argmax(pred, axis=-1)[0]
                true_class = midi_note - config.MIDI_MIN

                if pred_class == true_class:
                    correct += 1
                total += 1

        acc = correct / total if total > 0 else 0
        label = f"SNR={snr}dB" if snr is not None else "Clean"
        results[label] = acc

    return results


def evaluate_latency(model, X_sample, n_iterations: int = 1000) -> dict:
    """Measure inference latency."""
    import time

    # Warm up
    for _ in range(10):
        model.predict(X_sample[:1], verbose=0)

    # Measure
    times = []
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        model.predict(X_sample[:1], verbose=0)
        times.append(time.perf_counter() - t0)

    times = np.array(times) * 1000  # ms
    return {
        'mean_ms': np.mean(times),
        'median_ms': np.median(times),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
    }


def print_results(results: dict, title: str = "Evaluation Results"):
    """Pretty-print evaluation results."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print('=' * 60)

    for key, val in results.items():
        if isinstance(val, dict):
            print(f"\n  {key}:")
            for k2, v2 in val.items():
                if isinstance(v2, float):
                    print(f"    {k2:>20s}: {v2:.4f}")
                else:
                    print(f"    {k2:>20s}: {v2}")
        elif isinstance(val, float):
            print(f"  {key:>25s}: {val:.4f}")
        else:
            print(f"  {key:>25s}: {val}")

    print('=' * 60)


def main():
    parser = argparse.ArgumentParser(description='Evaluate pitch detection model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to Keras (.keras) or TFLite (.tflite) model')
    parser.add_argument('--variant', type=str, default='lightweight',
                        choices=['lightweight', 'medium', 'crepe_tiny'])
    parser.add_argument('--samples-per-note', type=int, default=50,
                        help='Samples per note for test set')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run latency benchmark')
    parser.add_argument('--noise-test', action='store_true',
                        help='Run noise robustness test')
    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.model}")
    model = load_model(args.model)

    # Prepare test data
    (_, _), (_, _), (X_test, y_test) = prepare_dataset(
        samples_per_note=args.samples_per_note,
        variant=args.variant,
    )

    if args.variant == 'crepe_tiny':
        X_test = X_test[..., np.newaxis]

    # Accuracy evaluation
    acc_results = evaluate_accuracy(model, X_test, y_test)
    print_results(acc_results, "Accuracy Evaluation")

    # Noise robustness
    if args.noise_test:
        noise_results = evaluate_noise_robustness(model)
        print_results(noise_results, "Noise Robustness")

    # Latency benchmark
    if args.benchmark:
        lat_results = evaluate_latency(model, X_test)
        print_results(lat_results, "Latency Benchmark")


if __name__ == '__main__':
    main()
