# Fine-Tuning the ESP32 Tuner with Real Audio

Although the tuner performs very well with synthetic audio, adding recordings from your actual guitar or ukulele will perfectly align the neural network to the exact harmonics of your physical instrument.

We have designed the absolute **easiest process** for you to do this without writing any new code.

## Step 1: Record your instrument
There are two ways to do this:

**Method A: Using our built-in recording tool (Easiest)**
Simply run the record command, pass the note you want to tune, and play it near your laptop mic!
```bash
uv run record --note E2 --duration 8
```
This will automatically launch a countdown, record 8 seconds of audio from your default mic, and save it neatly into the `data/real_audio/E2/` folder.

**Method B: Manual Folder Structure**
Create a folder structure on your computer where the folder name is the **exact note and octave** (e.g., `E2`, `A2`, `C#3`).

```text
python/data/real_audio/
├── E2/
│   ├── recording_1.wav
│   └── my_bass.wav
├── A2/
│   └── phone_recording.wav
└── D3/
    └── string_3_pluck.wav
```
You can drop as many `.wav` or `.ogg` files as you want inside these folders. They don't need to be perfectly trimmed; the script will automatically slice them into frames and ignore the silent parts!

## Step 2: Run the Fine-tuning Script

Once you have placed your files, run the automated fine-tuning command from your terminal:

```bash
cd python
uv run finetune
```

## What happens under the hood?
When you run the command, the script will:
1. Scan your `real_audio/` folders to interpret the note names and map them to their respective MIDI IDs.
2. Read all audio files, automatically slice them into 1024-sample frames, and apply the exact `log_mel` audio filters used on the ESP32.
3. Load the best frozen base model (`saved_models/lightweight_best.keras`).
4. Perform **Transfer Learning**: It drops the learning rate down very low (`1e-4`) so it doesn't destroy the synthetic knowledge, but adapts gently to your specific instrument's harmonics over a dozen epochs.
5. Save the updated model and re-export it to a new `_int8.tflite` compiled C array!
