"""
Fine-tuning Script

Used to fine-tune the existing base model with recordings of real instruments.
Scans data/real_audio/ for directories named by Note+Octave (e.g. 'E2', 'C#3').
Extracts log_mel features and applies transfer learning.

Usage:
    uv run finetune
"""

import argparse
import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow import keras
import soundfile as sf

import config
from features.preprocessing import preprocess_frame, is_silent
from features.feature_extraction import extract_features
from model.export import export_tflite, export_c_array


def parse_directory_to_midi(dirname: str) -> int:
    """e.g., 'E2' -> 40, 'C#3' -> 49"""
    from tuner.note_mapper import NoteMapper
    mapper = NoteMapper()
    # Handle C#3 -> note='C#', octave=3
    if len(dirname) < 2:
        return -1
    octave = int(dirname[-1])
    note = dirname[:-1]
    
    try:
        freq = mapper.get_note_frequency(note, octave)
        # We need MIDI. config.freq_to_midi returns float, we need exact class index + config.MIDI_MIN
        # Or simpler:
        midi = (octave + 1) * 12 + config.NOTE_NAMES.index(note)
        return midi
    except Exception as e:
        print(f"Skipping invalid directory format '{dirname}': {e}")
        return -1


def load_real_audio_dataset(data_dir: str):
    X_list = []
    y_list = []

    if not os.path.exists(data_dir):
        print(f"[!] Directory not found: {data_dir}")
        print("Please create it and add your audio files inside note folders (e.g. E2/)")
        return None, None

    dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    
    if not dirs:
        print(f"[!] No note folders found in {data_dir}. Expected e.g. 'E2/', 'A2/'")
        return None, None

    for d in dirs:
        midi_note = parse_directory_to_midi(d)
        if midi_note < config.MIDI_MIN or midi_note > config.MIDI_MAX:
            print(f"Skipping {d}: out of model bounds ({config.MIDI_MIN}-{config.MIDI_MAX})")
            continue
            
        class_idx = midi_note - config.MIDI_MIN
        
        folder_path = os.path.join(data_dir, d)
        files = glob.glob(os.path.join(folder_path, "*.wav")) + glob.glob(os.path.join(folder_path, "*.ogg"))
        
        print(f"Found {len(files)} files for note {d} (MIDI {midi_note})")
        for file in files:
            audio, sr = sf.read(file)
            
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
                
            # Resample if needed (very basic, scipy provides better resampling if required)
            if sr != config.SAMPLE_RATE:
                from scipy.signal import resample
                num_samples = int(len(audio) * float(config.SAMPLE_RATE) / sr)
                audio = resample(audio, num_samples)
                
            # Frame the audio
            for i in range(0, len(audio) - config.FRAME_SIZE, config.HOP_SIZE):
                frame = audio[i:i + config.FRAME_SIZE]
                if is_silent(frame, threshold_rms=0.01):
                    continue
                    
                processed = preprocess_frame(frame.astype(np.float32))
                feat = extract_features(processed, 'log_mel')
                
                X_list.append(feat)
                y_list.append(class_idx)

    if not X_list:
        print("[!] No valid audio frames extracted. Are your files mostly silent?")
        return None, None

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    
    # Shuffle
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    return X[indices], y[indices]


def main():
    parser = argparse.ArgumentParser(description='Fine-tune the model with real audio.')
    parser.add_argument('--data-dir', type=str, default='data/real_audio',
                        help='Directory containing note folders (E2, A2...)')
    parser.add_argument('--base-model', type=str, default='../saved_models/lightweight_best.keras',
                        help='Path to the base model to transfer learn from')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Max fine-tuning epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Fine-tuning learning rate (keep it low!)')
                        
    args = parser.parse_args()

    # Expand relative paths
    output_dir = os.path.dirname(args.base_model)
    if output_dir == '' or output_dir == '..':
        output_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_models')
    
    base_model_path = os.path.join(output_dir, 'lightweight_best.keras')
    data_dir = os.path.join(os.path.dirname(__file__), '..', args.data_dir)

    print("=== Loading Real Audio ===")
    X, y = load_real_audio_dataset(data_dir)
    
    if X is None:
        return

    print(f"\nExtracted {len(X)} training frames from real audio.")
    
    # Split 90/10 for validation
    split = int(len(X) * 0.9)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    print("\n=== Loading Base Model ===")
    model = keras.models.load_model(base_model_path)
    
    # Recompile with very low learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, 'lightweight_finetuned.keras'),
            save_best_only=True
        )
    ]
    
    print("\n=== Fine-Tuning ===")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=32,
        callbacks=callbacks
    )
    
    finetuned_path = os.path.join(output_dir, 'lightweight_finetuned.keras')
    if not os.path.exists(finetuned_path):
        model.save(finetuned_path)
        
    print("\n=== Exporting Fine-Tuned Model ===")
    tflite_path = export_tflite(
        model_path=finetuned_path,
        output_path=os.path.join(output_dir, 'lightweight_finetuned_int8.tflite'),
        quantize=True,
        quantize_full_int8=True,
    )
    export_c_array(tflite_path)
    print("\nFine-tuning completed successfully! Your custom model is in saved_models/")

if __name__ == '__main__':
    main()
