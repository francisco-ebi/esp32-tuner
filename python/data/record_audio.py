"""
Audio Recording Utility

Records audio from your laptop's microphone or audio interface and
automatically saves it to the correct note folder for fine-tuning.

Usage:
    uv run record --note E2 --duration 10
"""

import argparse
import os
import sys
import time

import config

try:
    import sounddevice as sd
    import soundfile as sf
except ImportError:
    print("Please install sounddevice and soundfile to record audio.")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description='Record real instrument audio for fine-tuning.')
    parser.add_argument('--note', type=str, required=True,
                        help='Target note directory (e.g., E2, C#3)')
    parser.add_argument('--duration', type=float, default=5.0,
                        help='Recording duration in seconds')
    parser.add_argument('--device', type=int, default=None,
                        help='Input device index (optional)')
    parser.add_argument('--list-devices', action='store_true',
                        help='List available audio devices and exit')

    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    # Prepare output directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_dir = os.path.join(base_dir, 'data', 'real_audio', args.note)
    os.makedirs(target_dir, exist_ok=True)

    # Output filename
    timestamp = int(time.time())
    filename = f"record_{timestamp}.wav"
    filepath = os.path.join(target_dir, filename)

    print(f"=== Audio Recording ===")
    print(f"Target note:  {args.note}")
    print(f"Duration:     {args.duration} s")
    print(f"Sample Rate:  {config.SAMPLE_RATE} Hz")
    print("-" * 30)
    
    # 3 second countdown
    for i in range(3, 0, -1):
        print(f"Starting in {i}...")
        time.sleep(1)
        
    print("\n[🔴] RECORDING NOW... (Play your instrument!)")
    
    try:
        # Record synchronously
        recording = sd.rec(
            int(args.duration * config.SAMPLE_RATE),
            samplerate=config.SAMPLE_RATE,
            channels=config.AUDIO_CHANNELS,
            dtype='float32',
            device=args.device
        )
        sd.wait()  # Wait until recording is finished
        
        print("\n[⏹️] Recording complete.")
        
        # Save to file
        sf.write(filepath, recording, config.SAMPLE_RATE)
        print(f"Saved to: {filepath}")
        print("\nYou can now run `uv run finetune` to train the model on this audio!")
        
    except Exception as e:
        print(f"\n[!] Error during recording: {e}")
        print("Try passing '--list-devices' to see your microphones and use '--device N'.")

if __name__ == '__main__':
    main()
