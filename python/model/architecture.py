"""
Model Architecture

Defines multiple model options for pitch detection:
  1. LightweightCNN  — Small dense network on Mel features (recommended for ESP32)
  2. CREPETiny       — Adapted CREPE-tiny on raw waveform (baseline)
  3. HybridModel     — NN coarse pitch + DSP refinement (most accurate)

All models output 88 classes (one per piano key, A0–C8).
"""

import config

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_lightweight_cnn(
    input_shape: tuple = config.MODEL_INPUT_SHAPE,
    num_classes: int = config.MODEL_NUM_CLASSES,
    name: str = 'lightweight_cnn',
) -> keras.Model:
    """
    Option 2 from the plan: Custom lightweight CNN.

    Small dense-layer network operating on a single Mel-spectrogram frame.
    Estimated INT8 size: ~40 KB.

    Architecture:
        Input(64) → Dense(128) → Dense(64) → Dense(88, softmax)
    """
    inputs = layers.Input(shape=input_shape, name='mel_input')
    x = layers.Dense(128, activation='relu', name='dense_1')(inputs)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.Dropout(0.2, name='dropout_1')(x)
    x = layers.Dense(64, activation='relu', name='dense_2')(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.Dropout(0.2, name='dropout_2')(x)
    
    pitch_output = layers.Dense(num_classes, activation='softmax', name='pitch_output')(x)
    cents_output = layers.Dense(1, activation='linear', name='cents_output')(x)

    model = keras.Model(inputs=inputs, outputs=[pitch_output, cents_output], name=name)

    return model


def build_medium_cnn(
    input_shape: tuple = config.MODEL_INPUT_SHAPE,
    num_classes: int = config.MODEL_NUM_CLASSES,
    name: str = 'medium_cnn',
) -> keras.Model:
    """
    A slightly larger model for better accuracy, still fits on ESP32.

    Architecture:
        Input(64) → Dense(256) → Dense(128) → Dense(64) → Dense(88, softmax)

    Estimated INT8 size: ~80 KB.
    """
    model = keras.Sequential([
        layers.Input(shape=input_shape, name='mel_input'),
        layers.Dense(256, activation='relu', name='dense_1'),
        layers.BatchNormalization(name='bn_1'),
        layers.Dropout(0.3, name='dropout_1'),
        layers.Dense(128, activation='relu', name='dense_2'),
        layers.BatchNormalization(name='bn_2'),
        layers.Dropout(0.3, name='dropout_2'),
        layers.Dense(64, activation='relu', name='dense_3'),
        layers.BatchNormalization(name='bn_3'),
        layers.Dropout(0.2, name='dropout_3'),
        layers.Dense(num_classes, activation='softmax', name='pitch_output'),
    ], name=name)

    return model


def build_crepe_tiny(
    frame_size: int = config.FRAME_SIZE,
    num_classes: int = config.MODEL_NUM_CLASSES,
    name: str = 'crepe_tiny',
) -> keras.Model:
    """
    Option 1: CREPE-Tiny adapted.

    Operates on raw waveform input (1024 samples).
    Uses 1D convolutions with small filter counts.
    Estimated INT8 size: ~125 KB.
    """
    inputs = layers.Input(shape=(frame_size, 1), name='waveform_input')

    x = layers.Conv1D(16, 512, strides=4, padding='same',
                      activation='relu', name='conv_1')(inputs)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.MaxPooling1D(2, name='pool_1')(x)

    x = layers.Conv1D(16, 64, padding='same',
                      activation='relu', name='conv_2')(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.MaxPooling1D(2, name='pool_2')(x)

    x = layers.Conv1D(24, 32, padding='same',
                      activation='relu', name='conv_3')(x)
    x = layers.BatchNormalization(name='bn_3')(x)
    x = layers.MaxPooling1D(2, name='pool_3')(x)

    x = layers.Conv1D(24, 16, padding='same',
                      activation='relu', name='conv_4')(x)
    x = layers.BatchNormalization(name='bn_4')(x)
    x = layers.MaxPooling1D(2, name='pool_4')(x)

    x = layers.Conv1D(32, 8, padding='same',
                      activation='relu', name='conv_5')(x)
    x = layers.BatchNormalization(name='bn_5')(x)
    x = layers.MaxPooling1D(2, name='pool_5')(x)

    x = layers.Flatten(name='flatten')(x)
    x = layers.Dense(64, activation='relu', name='dense_1')(x)
    x = layers.Dropout(0.25, name='dropout')(x)
    x = layers.Dense(num_classes, activation='softmax', name='pitch_output')(x)

    return keras.Model(inputs, x, name=name)


def build_model(variant: str = 'lightweight') -> keras.Model:
    """
    Factory function to build a model by name.

    Args:
        variant: 'lightweight', 'medium', or 'crepe_tiny'.

    Returns:
        Compiled Keras model.
    """
    if variant == 'lightweight':
        model = build_lightweight_cnn()
    elif variant == 'medium':
        model = build_medium_cnn()
    elif variant == 'crepe_tiny':
        model = build_crepe_tiny()
    else:
        raise ValueError(f"Unknown model variant: {variant}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=['sparse_categorical_crossentropy', 'mse'],
        loss_weights=[1.0, 0.1],
        metrics=[['accuracy'], ['mae']],
    )

    return model


if __name__ == '__main__':
    # Print summaries for all variants
    for variant in ['lightweight', 'medium', 'crepe_tiny']:
        print(f"\n{'=' * 60}")
        print(f"Model: {variant}")
        print('=' * 60)
        m = build_model(variant)
        m.summary()
