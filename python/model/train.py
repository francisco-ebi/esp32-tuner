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

    cache_file = os.path.join(cache_dir, f'features_{feature_type}_{samples_per_note}_with_cents.npz')

    if os.path.exists(cache_file):
        print(f"Loading cached features from {cache_file}")
        data = np.load(cache_file)
        X, y_pitch, y_cents = data['X'], data['y_pitch'], data['y_cents']
    else:
        print(f"Generating synthetic dataset ({samples_per_note} samples/note)...")
        audio_frames, midi_labels, freq_labels = generate_dataset(
            samples_per_note=samples_per_note
        )

        print(f"Extracting {feature_type} features...")
        features_list = []
        for i in range(len(audio_frames)):
            frame = preprocess_frame(audio_frames[i])

            if variant == 'crepe_tiny':
                feat = frame
            else:
                feat = extract_features(frame, feature_type=feature_type)
            features_list.append(feat)

        X = np.array(features_list, dtype=np.float32)
        y_pitch = (midi_labels - config.MIDI_MIN).astype(np.int32)
        
        y_cents = np.zeros_like(freq_labels)
        for i in range(len(midi_labels)):
            base_freq = config.midi_to_freq(midi_labels[i])
            if base_freq > 0:
                y_cents[i] = np.log2(freq_labels[i] / base_freq) * 1200.0

        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(cache_file, X=X, y_pitch=y_pitch, y_cents=y_cents)
        print(f"Cached features to {cache_file}")

    # Split: 80% train, 10% val, 10% test
    n = len(X)
    n_test = int(n * config.TEST_SPLIT)
    n_val = int(n * config.VALIDATION_SPLIT)

    X_test = X[:n_test]
    y_test_pitch = y_pitch[:n_test]
    y_test_cents = y_cents[:n_test]
    
    X_val = X[n_test:n_test + n_val]
    y_val_pitch = y_pitch[n_test:n_test + n_val]
    y_val_cents = y_cents[n_test:n_test + n_val]
    
    X_train = X[n_test + n_val:]
    y_train_pitch = y_pitch[n_test + n_val:]
    y_train_cents = y_cents[n_test + n_val:]

    print(f"Dataset split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    
    y_train = (y_train_pitch, y_train_cents)
    y_val = (y_val_pitch, y_val_cents)
    y_test = (y_test_pitch, y_test_cents)
    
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
            monitor='val_pitch_output_accuracy',
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Train
    print(f"\nTraining for up to {epochs} epochs...")
    t0 = time.time()

    # Wrap in tf.data.Dataset to avoid Python 3.12 Keras typing bugs with DictWrapper
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).batch(batch_size)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    elapsed = time.time() - t0
    print(f"\nTraining complete in {elapsed:.1f}s")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(batch_size)
    results = model.evaluate(test_ds, verbose=0)
    print(f"  Test metrics: {results}")

    # Save final model
    final_path = os.path.join(output_dir, f'{variant}_final.keras')
    model.save(final_path)
    print(f"\nModel saved to {final_path}")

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
