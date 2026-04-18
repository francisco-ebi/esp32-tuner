"""
Graphical Audio Recording Utility

A lean, minimal, and efficient Tkinter UI for recording audio samples
for fine-tuning.
"""

import os
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import config

try:
    import sounddevice as sd
    import soundfile as sf
except ImportError:
    print("Please install sounddevice and soundfile to record audio.")
    sys.exit(1)


class RecorderApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ESP32-Tuner: Finetune Recorder")
        self.geometry("380x300")
        self.resizable(False, False)
        
        # Configure grid
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        
        self.create_widgets()

    def create_widgets(self):
        main_frame = ttk.Frame(self, padding="20 20 20 20")
        main_frame.grid(column=0, row=0, sticky=(tk.N, tk.W, tk.E, tk.S))
        
        # Note Selection
        ttk.Label(main_frame, text="Target Note:", font=("Arial", 12, "bold")).grid(column=0, row=0, sticky=tk.W, pady=5)
        
        # Build standard guitar/bass tuning choices
        standard_tunings = [
            'E2', 'A2', 'D3', 'G3', 'B3', 'E4', 
            'B1', 'E1', 'A1', 'D2', 'G2', 'C3', 'C4'
        ]
        self.note_var = tk.StringVar(value='E2')
        self.note_cb = ttk.Combobox(main_frame, textvariable=self.note_var, values=standard_tunings, state="normal")
        self.note_cb.grid(column=1, row=0, sticky=(tk.W, tk.E), pady=5)
        
        # Duration Selection
        ttk.Label(main_frame, text="Duration (s):", font=("Arial", 12, "bold")).grid(column=0, row=1, sticky=tk.W, pady=5)
        
        self.duration_var = tk.DoubleVar(value=5.0)
        self.duration_spin = ttk.Spinbox(main_frame, from_=1.0, to=30.0, increment=1.0, textvariable=self.duration_var)
        self.duration_spin.grid(column=1, row=1, sticky=(tk.W, tk.E), pady=5)
        
        # Device Selection
        ttk.Label(main_frame, text="Microphone:", font=("Arial", 12, "bold")).grid(column=0, row=2, sticky=tk.W, pady=5)
        
        devices = sd.query_devices()
        input_devices = [f"{i}: {d['name']}" for i, d in enumerate(devices) if d['max_input_channels'] > 0]
        
        self.device_var = tk.StringVar(value=input_devices[0] if input_devices else "Default")
        self.device_cb = ttk.Combobox(main_frame, textvariable=self.device_var, values=input_devices, state="readonly")
        self.device_cb.grid(column=1, row=2, sticky=(tk.W, tk.E), pady=5)
        
        # Record Button
        self.record_btn = ttk.Button(main_frame, text="⏺ RECORD ALL", command=self.start_recording)
        self.record_btn.grid(column=0, row=3, columnspan=2, pady=20, ipady=10, sticky=(tk.W, tk.E))
        
        # Status Label
        self.status_var = tk.StringVar(value="Ready to record.")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var, font=("Arial", 11), foreground="gray")
        self.status_label.grid(column=0, row=4, columnspan=2, pady=5)
        
        # Progress Bar
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(main_frame, variable=self.progress_var, maximum=100)
        self.progress.grid(column=0, row=5, columnspan=2, sticky=(tk.W, tk.E), pady=10)

    def start_recording(self):
        note = self.note_var.get().strip()
        if not note:
            messagebox.showerror("Error", "Please select or type a valid note (e.g. E2)")
            return
            
        try:
            duration = float(self.duration_var.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid duration.")
            return

        device_str = self.device_var.get()
        device_idx = int(device_str.split(':')[0]) if ':' in device_str else None

        # Lock UI
        self.record_btn.config(state="disabled")
        self.status_var.set("Recording...")
        self.status_label.config(foreground="red")
        self.progress_var.set(0)

        # Run recording in background
        thread = threading.Thread(target=self._record_thread, args=(note, duration, device_idx))
        thread.start()
        
        # Start progress updater
        self._update_progress(duration, time.time())

    def _update_progress(self, total_duration, start_time):
        elapsed = time.time() - start_time
        if elapsed < total_duration:
            percentage = (elapsed / total_duration) * 100
            self.progress_var.set(percentage)
            self.after(50, lambda: self._update_progress(total_duration, start_time))
        else:
            self.progress_var.set(100)

    def _record_thread(self, note, duration, device_idx):
        try:
            recording = sd.rec(
                int(duration * config.SAMPLE_RATE),
                samplerate=config.SAMPLE_RATE,
                channels=config.AUDIO_CHANNELS,
                dtype='float32',
                device=device_idx
            )
            sd.wait()

            # Prepare directories
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            target_dir = os.path.join(base_dir, 'data', 'real_audio', note)
            os.makedirs(target_dir, exist_ok=True)
            
            timestamp = int(time.time())
            filepath = os.path.join(target_dir, f"gui_rec_{note}_{timestamp}.wav")
            
            sf.write(filepath, recording, config.SAMPLE_RATE)
            
            self.after(0, self._recording_complete, filepath)
            
        except Exception as e:
            self.after(0, self._recording_error, str(e))

    def _recording_complete(self, filepath):
        self.status_var.set(f"Saved: {os.path.basename(filepath)}")
        self.status_label.config(foreground="green")
        self.record_btn.config(state="normal")
        self.progress_var.set(0)

    def _recording_error(self, error_msg):
        self.status_var.set("Error during recording.")
        self.status_label.config(foreground="red")
        self.record_btn.config(state="normal")
        messagebox.showerror("Recording Error", error_msg)


def main():
    app = RecorderApp()
    app.mainloop()

if __name__ == "__main__":
    main()
