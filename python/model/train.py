"""
Training Script

End-to-end training pipeline:
  1. Generate (or load) synthetic dataset
  2. Extract features (Mel-spectrogram)
  3. Split into train / val / test
  4. Train the model with early stopping
  5. Save the trained model

Usage:
    python train.py --variant lightweight --epochs 100
    python train.py --variant medium --epochs 200 --samples-per-note 500
"""

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

import tensorflow as tf
from tensorflow import keras

from model.architecture import build_model
from data.generate_synthetic import generate_dataset
from features.preprocessing import preprocess_frame
from features.feature_extraction import extract_features


def prepare_dataset(
    samples_per_note: int = config.SYNTH_SAMPLES_PER_NOTE,
    feature_type: str = 'log_mel',
    variant: str = 'lightweight',
    cache_dir: str = None,
) -> tuple:
    """
    Generate or load data, extract features, and split into train/val/test.

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test)
    """
    if cache_dir is None:
        cache_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'generated'
        )

    cache_file = os.path.join(cache_dir, f'features_{feature_type}_{samples_per_note}.npz')

    if os.path.exists(cache_file):
        print(f"Loading cached features from {cache_file}")
        data = np.load(cache_file)
        X, y = data['X'], data['y']
    else:
        print(f"Generating synthetic dataset ({samples_per_note} samples/note)...")
        audio_frames, midi_labels, _ = generate_dataset(
            samples_per_note=samples_per_note
        )

        print(f"Extracting {feature_type} features...")
        features_list = []
        for i in range(len(audio_frames)):
            frame = preprocess_frame(audio_frames[i])

            if variant == 'crepe_tiny':
                # Raw waveform for CREPE
                feat = frame
            else:
                feat = extract_features(frame, feature_type=feature_type)
            features_list.append(feat)

        X = np.array(features_list, dtype=np.float32)
        # Convert MIDI note (21–108) to class index (0–87)
        y = (midi_labels - config.MIDI_MIN).astype(np.int32)

        # Cache to disk
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(cache_file, X=X, y=y)
        print(f"Cached features to {cache_file}")

    # Split: 80% train, 10% val, 10% test
    n = len(X)
    n_test = int(n * config.TEST_SPLIT)
    n_val = int(n * config.VALIDATION_SPLIT)

    X_test, y_test = X[:n_test], y[:n_test]
    X_val, y_val = X[n_test:n_test + n_val], y[n_test:n_test + n_val]
    X_train, y_train = X[n_test + n_val:], y[n_test + n_val:]

    print(f"Dataset split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def train(
    variant: str = 'lightweight',
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    samples_per_note: int = config.SYNTH_SAMPLES_PER_NOTE,
    output_dir: str = None,
) -> tuple:
    """
    Full training pipeline.

    Returns:
        (model, history) — the trained model and training history.
    """
    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), '..', 'saved_models'
        )
    os.makedirs(output_dir, exist_ok=True)

    # Prepare data
    feature_type = 'log_mel'
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = prepare_dataset(
        samples_per_note=samples_per_note,
        feature_type=feature_type,
        variant=variant,
    )

    # For CREPE-tiny, reshape to (N, frame_size, 1)
    if variant == 'crepe_tiny':
        X_train = X_train[..., np.newaxis]
        X_val = X_val[..., np.newaxis]
        X_test = X_test[..., np.newaxis]

    # Build model
    print(f"\nBuilding model: {variant}")
    model = build_model(variant)
    model.summary()

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=config.EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, f'{variant}_best.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Train
    print(f"\nTraining for up to {epochs} epochs...")
    t0 = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.1f}s")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test loss:     {test_loss:.4f}")
    print(f"  Test accuracy: {test_acc:.4f} ({test_acc * 100:.1f}%)")

    # Save final model
    final_path = os.path.join(output_dir, f'{variant}_final.keras')
    model.save(final_path)
    print(f"\nModel saved to {final_path}")

    # Also save as SavedModel for TFLite conversion
    saved_model_path = os.path.join(output_dir, f'{variant}_saved_model')
    model.export(saved_model_path)
    print(f"SavedModel exported to {saved_model_path}")

    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train pitch detection model')
    parser.add_argument('--variant', type=str, default='lightweight',
                        choices=['lightweight', 'medium', 'crepe_tiny'],
                        help='Model variant to train')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                        help='Maximum training epochs')
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE,
                        help='Training batch size')
    parser.add_argument('--samples-per-note', type=int,
                        default=config.SYNTH_SAMPLES_PER_NOTE,
                        help='Synthetic samples per MIDI note')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save trained models')

    args = parser.parse_args()

    model, history = train(
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_note=args.samples_per_note,
        output_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()
