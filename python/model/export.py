"""
TFLite Export & Quantization

Converts a trained Keras model to TensorFlow Lite format with INT8
quantization for deployment on the ESP32-S3.

Usage:
    python export.py --model ../saved_models/lightweight_final.keras
    python export.py --model ../saved_models/lightweight_final.keras --no-quantize
"""

import argparse
import os
import sys
import subprocess
import numpy as np

import config

import tensorflow as tf


def create_representative_dataset(
    n_samples: int = 500,
    feature_type: str = 'log_mel',
):
    """
    Generator that yields representative input samples for INT8 calibration.

    The converter uses these samples to determine the dynamic range of
    activations, enabling accurate quantization.
    """
    from data.generate_synthetic import generate_dataset
    from features.preprocessing import preprocess_frame
    from features.feature_extraction import extract_features

    # Generate a small dataset for calibration
    audio_frames, _, _ = generate_dataset(
        samples_per_note=max(1, n_samples // config.NUM_NOTES),
        seed=123,
    )

    def representative_data_gen():
        for i in range(min(n_samples, len(audio_frames))):
            frame = preprocess_frame(audio_frames[i])
            feat = extract_features(frame, feature_type=feature_type)
            # Add batch dimension
            yield [feat[np.newaxis, :].astype(np.float32)]

    return representative_data_gen


def export_tflite(
    model_path: str,
    output_path: str = None,
    quantize: bool = True,
    quantize_full_int8: bool = True,
) -> str:
    """
    Convert a Keras model to TFLite, optionally with INT8 quantization.

    Args:
        model_path: Path to .keras model file.
        output_path: Output .tflite path (auto-generated if None).
        quantize: Whether to apply optimization.
        quantize_full_int8: If True, produce full INT8 model (inputs/outputs
                            also quantized). Required for TFLM on ESP32.

    Returns:
        Path to the generated .tflite file.
    """
    print(f"Loading model from {model_path}")
    model = tf.keras.models.load_model(model_path)

    if output_path is None:
        base = os.path.splitext(model_path)[0]
        suffix = '_int8' if quantize else '_fp32'
        output_path = f"{base}{suffix}.tflite"

    # Convert
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if quantize_full_int8:
            print("Generating representative dataset for INT8 calibration...")
            converter.representative_dataset = create_representative_dataset()
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            ]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            print("Full INT8 quantization enabled")
        else:
            print("Dynamic range quantization enabled")

    print("Converting to TFLite...")
    tflite_model = converter.convert()

    # Save
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"TFLite model saved to {output_path} ({size_kb:.1f} KB)")

    return output_path


def export_c_array(
    tflite_path: str,
    output_path: str = None,
    variable_name: str = 'tuner_model_data',
) -> str:
    """
    Convert a .tflite file to a C byte array for embedding in firmware.

    Equivalent to: xxd -i model.tflite > model_data.cc

    Args:
        tflite_path: Path to .tflite file.
        output_path: Output .cc path (auto-generated if None).
        variable_name: Name of the C array variable.

    Returns:
        Path to the generated .cc file.
    """
    if output_path is None:
        output_path = os.path.splitext(tflite_path)[0] + '_data.cc'

    with open(tflite_path, 'rb') as f:
        data = f.read()

    # Generate C array
    lines = [
        f'// Auto-generated from {os.path.basename(tflite_path)}',
        f'// Model size: {len(data)} bytes ({len(data) / 1024:.1f} KB)',
        f'',
        f'#include <cstdint>',
        f'',
        f'alignas(8) const unsigned char {variable_name}[] = {{',
    ]

    # Write hex bytes, 12 per line
    for i in range(0, len(data), 12):
        chunk = data[i:i + 12]
        hex_bytes = ', '.join(f'0x{b:02x}' for b in chunk)
        lines.append(f'  {hex_bytes},')

    lines.append('};')
    lines.append(f'const unsigned int {variable_name}_len = {len(data)};')
    lines.append('')

    # Also generate header
    header_path = os.path.splitext(output_path)[0] + '.h'
    header_lines = [
        f'#pragma once',
        f'#include <cstdint>',
        f'',
        f'extern const unsigned char {variable_name}[];',
        f'extern const unsigned int {variable_name}_len;',
        f'',
    ]

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    with open(header_path, 'w') as f:
        f.write('\n'.join(header_lines))

    print(f"C array saved to {output_path}")
    print(f"Header saved to {header_path}")

    return output_path


def validate_tflite(tflite_path: str, n_tests: int = 100) -> dict:
    """
    Quick validation of the TFLite model against random test inputs.

    Returns accuracy metrics.
    """
    from data.generate_synthetic import generate_tone
    from features.preprocessing import preprocess_frame
    from features.feature_extraction import extract_features

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_dtype = input_details[0]['dtype']
    input_scale = input_details[0].get('quantization_parameters', {}).get('scales', [1.0])
    input_zero_point = input_details[0].get('quantization_parameters', {}).get('zero_points', [0])

    correct = 0
    total = 0
    rng = np.random.RandomState(42)

    for _ in range(n_tests):
        midi_note = rng.randint(config.MIDI_MIN, config.MIDI_MAX + 1)
        freq = config.midi_to_freq(midi_note)
        waveform = rng.choice(['sine', 'pluck', 'sawtooth'])

        frame = generate_tone(freq=freq, waveform=waveform)
        processed = preprocess_frame(frame)
        features = extract_features(processed, feature_type='log_mel')

        # Quantize input if needed
        input_data = features[np.newaxis, :].astype(np.float32)
        if input_dtype == np.int8:
            if len(input_scale) > 0 and input_scale[0] != 0:
                input_data = (input_data / input_scale[0] + input_zero_point[0])
            input_data = np.clip(input_data, -128, 127).astype(np.int8)

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        tensors = [interpreter.get_tensor(out['index']) for out in output_details]
        pitch_tensor = tensors[0] if tensors[0].shape[-1] > 1 else tensors[1]

        pred_class = np.argmax(pitch_tensor, axis=-1)[0]
        true_class = midi_note - config.MIDI_MIN

        if pred_class == true_class:
            correct += 1
        total += 1

    accuracy = correct / total
    print(f"TFLite validation: {correct}/{total} = {accuracy:.1%}")
    return {'accuracy': accuracy, 'correct': correct, 'total': total}


def main():
    parser = argparse.ArgumentParser(
        description='Export Keras model to TFLite for ESP32 deployment'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained Keras model (.keras)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output .tflite path')
    parser.add_argument('--no-quantize', action='store_true',
                        help='Skip quantization (FP32 export)')
    parser.add_argument('--dynamic-range', action='store_true',
                        help='Use dynamic range quantization instead of full INT8')
    parser.add_argument('--export-c', action='store_true',
                        help='Also export as C byte array for firmware embedding')
    parser.add_argument('--validate', action='store_true',
                        help='Validate the exported TFLite model')

    args = parser.parse_args()

    # Export
    tflite_path = export_tflite(
        model_path=args.model,
        output_path=args.output,
        quantize=not args.no_quantize,
        quantize_full_int8=not args.dynamic_range and not args.no_quantize,
    )

    # C array
    if args.export_c:
        export_c_array(tflite_path)

    # Validate
    if args.validate:
        validate_tflite(tflite_path)


if __name__ == '__main__':
    main()
