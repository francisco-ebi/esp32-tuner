"""
Pitch Detector — Inference Wrapper

Wraps the TFLite (or Keras) model for real-time pitch detection.
Handles the full pipeline: preprocessing → features → inference → note mapping.

Also includes a YIN-based DSP detector for comparison / hybrid mode.
"""

import time
import numpy as np
from typing import Optional

import config

from features.preprocessing import preprocess_frame, is_silent
from features.feature_extraction import extract_features, get_default_filterbank
from tuner.note_mapper import NoteMapper


class NNPitchDetector:
    """
    Neural-network-based pitch detector.

    Loads a TFLite model and runs inference on audio frames.
    """

    def __init__(
        self,
        model_path: str,
        note_mapper: Optional[NoteMapper] = None,
        confidence_threshold: float = 0.3,
    ):
        self.model_path = model_path
        self.note_mapper = note_mapper or NoteMapper()
        self.confidence_threshold = confidence_threshold

        # Load model
        if model_path.endswith('.tflite'):
            self._init_tflite(model_path)
        else:
            self._init_keras(model_path)

        # Pre-warm the filterbank
        get_default_filterbank()

        # Timing stats
        self._last_inference_ms = 0.0

    def _init_tflite(self, path: str):
        import tensorflow as tf
        self._backend = 'tflite'
        self._interpreter = tf.lite.Interpreter(model_path=path)
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

    def _init_keras(self, path: str):
        import tensorflow as tf
        self._backend = 'keras'
        self._model = tf.keras.models.load_model(path)

    def detect(self, frame: np.ndarray) -> dict:
        """
        Detect pitch from a raw audio frame.

        Args:
            frame: Raw audio, shape (frame_size,).

        Returns:
            Note info dict (from NoteMapper), plus 'latency_ms' and
            'is_silent' fields.
        """
        t0 = time.perf_counter()

        # Silence detection
        if is_silent(frame):
            self._last_inference_ms = 0.0
            result = self.note_mapper._empty_result()
            result['is_silent'] = True
            result['confidence'] = 0.0
            result['latency_ms'] = 0.0
            return result

        # Preprocess
        processed = preprocess_frame(frame)

        # Feature extraction
        features = extract_features(processed, feature_type='log_mel')

        # Inference
        if self._backend == 'tflite':
            probabilities = self._infer_tflite(features)
        else:
            probabilities = self._infer_keras(features)

        # Get top prediction
        class_idx = int(np.argmax(probabilities))
        confidence = float(probabilities[class_idx])

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._last_inference_ms = elapsed_ms

        # Below confidence threshold → no detection
        if confidence < self.confidence_threshold:
            result = self.note_mapper._empty_result()
            result['is_silent'] = False
            result['confidence'] = confidence
            result['latency_ms'] = elapsed_ms
            return result

        # Map to note info
        result = self.note_mapper.class_to_note_info(class_idx, confidence)
        result['is_silent'] = False
        result['latency_ms'] = elapsed_ms
        return result

    def _infer_tflite(self, features: np.ndarray) -> np.ndarray:
        input_data = features[np.newaxis, :].astype(np.float32)

        # Handle INT8 quantization
        input_dtype = self._input_details[0]['dtype']
        if input_dtype == np.int8:
            params = self._input_details[0].get('quantization_parameters', {})
            scale = params.get('scales', [1.0])[0]
            zero_point = params.get('zero_points', [0])[0]
            if scale != 0:
                input_data = (input_data / scale + zero_point)
            input_data = np.clip(input_data, -128, 127).astype(np.int8)

        self._interpreter.set_tensor(
            self._input_details[0]['index'], input_data
        )
        self._interpreter.invoke()
        output = self._interpreter.get_tensor(
            self._output_details[0]['index']
        )[0]

        # Dequantize output if INT8
        output_dtype = self._output_details[0]['dtype']
        if output_dtype == np.int8:
            params = self._output_details[0].get('quantization_parameters', {})
            scale = params.get('scales', [1.0])[0]
            zero_point = params.get('zero_points', [0])[0]
            output = (output.astype(np.float32) - zero_point) * scale

        return output.astype(np.float32)

    def _infer_keras(self, features: np.ndarray) -> np.ndarray:
        input_data = features[np.newaxis, :].astype(np.float32)
        output = self._model.predict(input_data, verbose=0)
        return output[0]

    @property
    def last_inference_ms(self) -> float:
        return self._last_inference_ms


class YINPitchDetector:
    """
    YIN autocorrelation-based pitch detector (DSP baseline).

    Used for comparison and for the hybrid approach's refinement stage.
    Reference: de Cheveigné & Kawahara (2002).
    """

    def __init__(
        self,
        sr: int = config.SAMPLE_RATE,
        min_freq: float = config.MIN_FREQ,
        max_freq: float = config.MAX_FREQ,
        threshold: float = 0.15,
        note_mapper: Optional[NoteMapper] = None,
    ):
        self.sr = sr
        self.min_lag = int(sr / max_freq)
        self.max_lag = int(sr / min_freq)
        self.threshold = threshold
        self.note_mapper = note_mapper or NoteMapper()

    def detect(self, frame: np.ndarray) -> dict:
        """
        Detect pitch using the YIN algorithm.

        Args:
            frame: Raw audio, shape (frame_size,).

        Returns:
            Note info dict.
        """
        t0 = time.perf_counter()

        if is_silent(frame):
            result = self.note_mapper._empty_result()
            result['is_silent'] = True
            result['confidence'] = 0.0
            result['latency_ms'] = 0.0
            return result

        freq = self._yin_pitch(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if freq <= 0:
            result = self.note_mapper._empty_result()
            result['is_silent'] = False
            result['confidence'] = 0.0
            result['latency_ms'] = elapsed_ms
            return result

        result = self.note_mapper.freq_to_note_info(freq)
        result['is_silent'] = False
        result['confidence'] = 1.0
        result['latency_ms'] = elapsed_ms
        return result

    def _yin_pitch(self, frame: np.ndarray) -> float:
        """Core YIN algorithm. Returns detected frequency or 0."""
        n = len(frame)
        tau_max = min(self.max_lag, n // 2)
        tau_min = max(self.min_lag, 2)

        # Step 1 & 2: Difference function + cumulative mean normalized
        d = np.zeros(tau_max, dtype=np.float32)
        for tau in range(1, tau_max):
            diff = frame[:n - tau] - frame[tau:n]
            d[tau] = np.sum(diff ** 2)

        # Cumulative mean normalized difference
        d_prime = np.ones(tau_max, dtype=np.float32)
        running_sum = 0.0
        for tau in range(1, tau_max):
            running_sum += d[tau]
            if running_sum == 0:
                d_prime[tau] = 1.0
            else:
                d_prime[tau] = d[tau] * tau / running_sum

        # Step 3: Absolute threshold
        tau = tau_min
        while tau < tau_max - 1:
            if d_prime[tau] < self.threshold:
                # Find the local minimum before returning
                while tau + 1 < tau_max and d_prime[tau + 1] < d_prime[tau]:
                    tau += 1
                    
                # Parabolic interpolation for sub-sample precision
                if tau > 0 and tau < tau_max - 1:
                    alpha = d_prime[tau - 1]
                    beta = d_prime[tau]
                    gamma = d_prime[tau + 1]
                    denom = alpha - 2 * beta + gamma
                    if abs(denom) > 1e-10:
                        correction = 0.5 * (alpha - gamma) / denom
                        tau_refined = tau + correction
                    else:
                        tau_refined = tau
                else:
                    tau_refined = tau

                return self.sr / tau_refined
            tau += 1

        return 0.0


class HybridPitchDetector:
    """
    Hybrid detector: NN for coarse pitch + YIN for fine-grained cents.

    Combines the noise robustness of the neural network with the
    sub-cent precision of autocorrelation.
    """

    def __init__(
        self,
        model_path: str,
        note_mapper: Optional[NoteMapper] = None,
    ):
        self.note_mapper = note_mapper or NoteMapper()
        self.nn_detector = NNPitchDetector(
            model_path, self.note_mapper,
        )
        self.yin_detector = YINPitchDetector(
            note_mapper=self.note_mapper,
        )

    def detect(self, frame: np.ndarray) -> dict:
        """
        Two-stage detection:
        1. NN determines the note (coarse pitch).
        2. YIN refines the exact frequency for precise cents offset.
        """
        t0 = time.perf_counter()

        # Stage 1: NN coarse detection
        nn_result = self.nn_detector.detect(frame)

        if nn_result.get('is_silent') or nn_result.get('note') == '—':
            return nn_result

        # Stage 2: YIN refinement
        yin_result = self.yin_detector.detect(frame)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        # Use NN's note classification but YIN's frequency for cents
        if yin_result.get('note') != '—' and yin_result.get('frequency', 0) > 0:
            # Check if YIN agrees with NN (within ±1 semitone)
            nn_midi = nn_result.get('midi', 0)
            yin_midi = yin_result.get('midi', 0)

            if abs(nn_midi - yin_midi) <= 1:
                # YIN and NN agree — use YIN's precise frequency
                # but with NN's confidence
                refined = self.note_mapper.freq_to_note_info(
                    yin_result['frequency']
                )
                refined['confidence'] = nn_result.get('confidence', 0)
                refined['is_silent'] = False
                refined['latency_ms'] = elapsed_ms
                refined['method'] = 'hybrid'
                return refined

        # Fallback to NN result if YIN disagrees
        nn_result['latency_ms'] = elapsed_ms
        nn_result['method'] = 'nn_only'
        return nn_result
