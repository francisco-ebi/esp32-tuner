"""
Real-time Audio Capture

Wraps sounddevice for real-time microphone input, providing audio frames
to the tuner pipeline. Designed to mirror the I2S capture that will happen
on the ESP32 in Phase 2.
"""

import queue
import threading
import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None  # graceful degradation for environments without audio

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class AudioCapture:
    """
    Continuously captures audio from the default microphone and provides
    frames via a thread-safe queue.

    Usage:
        capture = AudioCapture()
        capture.start()
        while True:
            frame = capture.get_frame()   # blocking
            process(frame)
        capture.stop()
    """

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        frame_size: int = config.FRAME_SIZE,
        hop_size: int = config.HOP_SIZE,
        channels: int = config.AUDIO_CHANNELS,
        max_queue_size: int = 16,
    ):
        if sd is None:
            raise RuntimeError(
                "sounddevice is not installed. "
                "Install it with: pip install sounddevice"
            )

        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.hop_size = hop_size
        self.channels = channels
        self.max_queue_size = max_queue_size

        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_size)
        self._stream: sd.InputStream | None = None
        self._buffer = np.zeros(frame_size, dtype=np.float32)
        self._buffer_pos = 0
        self._lock = threading.Lock()
        self._running = False

    def _audio_callback(self, indata: np.ndarray, frames: int,
                        time_info, status):
        """Called by sounddevice for each block of audio."""
        if status:
            # Overflow / underflow warnings (non-fatal)
            pass

        # Take mono channel
        mono = indata[:, 0].astype(np.float32)

        with self._lock:
            remaining = len(mono)
            offset = 0

            while remaining > 0:
                space = self.frame_size - self._buffer_pos
                take = min(space, remaining)

                self._buffer[self._buffer_pos:self._buffer_pos + take] = \
                    mono[offset:offset + take]
                self._buffer_pos += take
                offset += take
                remaining -= take

                # Frame is full → emit it
                if self._buffer_pos >= self.frame_size:
                    try:
                        self._queue.put_nowait(self._buffer.copy())
                    except queue.Full:
                        # Drop oldest frame
                        try:
                            self._queue.get_nowait()
                        except queue.Empty:
                            pass
                        self._queue.put_nowait(self._buffer.copy())

                    # Slide buffer by hop_size (overlap)
                    overlap = self.frame_size - self.hop_size
                    self._buffer[:overlap] = self._buffer[self.hop_size:]
                    self._buffer_pos = overlap

    def start(self):
        """Start capturing audio from the microphone."""
        if self._running:
            return

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype='float32',
            blocksize=self.hop_size,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._running = True

    def stop(self):
        """Stop capturing audio."""
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def get_frame(self, timeout: float = 1.0) -> np.ndarray | None:
        """
        Get the next audio frame (blocking).

        Returns:
            numpy array of shape (frame_size,) or None on timeout.
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_frame_nonblocking(self) -> np.ndarray | None:
        """Get the next audio frame (non-blocking). Returns None if empty."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    @property
    def is_running(self) -> bool:
        return self._running

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
