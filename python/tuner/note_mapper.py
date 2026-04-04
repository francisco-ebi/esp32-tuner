"""
Note Mapper

Converts detected frequencies or model class indices to musical note
information (note name, octave, cents deviation).

This module is used by both the Python prototype and will be ported
to C++ for the ESP32 firmware.
"""

import math
import config


class NoteMapper:
    """
    Maps frequencies and model outputs to musical note information.

    Supports configurable A4 reference frequency.
    """

    def __init__(self, a4_freq: float = config.A4_FREQ):
        self.a4_freq = a4_freq
        self._note_names = config.NOTE_NAMES

        # Pre-compute all note frequencies for the current A4 reference
        self._frequencies = {}
        for midi in range(config.MIDI_MIN, config.MIDI_MAX + 1):
            self._frequencies[midi] = self.a4_freq * (
                2 ** ((midi - config.MIDI_A4) / 12)
            )

    def set_reference(self, a4_freq: float):
        """Update the A4 reference frequency and recompute all notes."""
        self.a4_freq = a4_freq
        for midi in range(config.MIDI_MIN, config.MIDI_MAX + 1):
            self._frequencies[midi] = self.a4_freq * (
                2 ** ((midi - config.MIDI_A4) / 12)
            )

    def class_index_to_midi(self, class_index: int) -> int:
        """Convert model output class (0–87) to MIDI note (21–108)."""
        return class_index + config.MIDI_MIN

    def midi_to_class_index(self, midi_note: int) -> int:
        """Convert MIDI note (21–108) to model class (0–87)."""
        return midi_note - config.MIDI_MIN

    def freq_to_note_info(self, frequency: float) -> dict:
        """
        Convert a frequency to complete note information.

        Args:
            frequency: Detected frequency in Hz.

        Returns:
            dict with keys:
                - 'note': Note name (e.g., 'A')
                - 'octave': Octave number (e.g., 4)
                - 'name_full': Full name (e.g., 'A4')
                - 'midi': MIDI note number
                - 'cents': Deviation in cents from nearest note
                - 'frequency': Input frequency
                - 'target_frequency': Frequency of the nearest note
                - 'in_tune': Boolean, True if |cents| < threshold
                - 'status': 'in_tune', 'close', or 'off'
        """
        if frequency <= 0:
            return self._empty_result()

        # Calculate semitones from A4
        semitones_from_a4 = 12 * math.log2(frequency / self.a4_freq)
        nearest_semitone = round(semitones_from_a4)
        cents = (semitones_from_a4 - nearest_semitone) * 100

        # MIDI note number
        midi = nearest_semitone + config.MIDI_A4

        # Clamp to valid range
        if midi < config.MIDI_MIN or midi > config.MIDI_MAX:
            return self._empty_result()

        # Note name and octave
        note = self._note_names[midi % 12]
        octave = (midi // 12) - 1

        # Target frequency of the nearest note
        target_freq = self._frequencies.get(midi, frequency)

        # Tuning status
        abs_cents = abs(cents)
        if abs_cents < config.CENTS_IN_TUNE_THRESHOLD:
            status = 'in_tune'
        elif abs_cents < config.CENTS_CLOSE_THRESHOLD:
            status = 'close'
        else:
            status = 'off'

        return {
            'note': note,
            'octave': octave,
            'name_full': f'{note}{octave}',
            'midi': midi,
            'cents': cents,
            'frequency': frequency,
            'target_frequency': target_freq,
            'in_tune': abs_cents < config.CENTS_IN_TUNE_THRESHOLD,
            'status': status,
        }

    def class_to_note_info(self, class_index: int,
                           confidence: float = 1.0) -> dict:
        """
        Convert a model class index to note info.

        Uses the exact frequency of the note (no cents offset,
        since the classifier gives integer notes).
        """
        midi = self.class_index_to_midi(class_index)
        freq = self._frequencies.get(midi, 0)

        info = self.freq_to_note_info(freq)
        info['confidence'] = confidence
        info['cents'] = 0.0  # classification gives exact note
        info['in_tune'] = True
        info['status'] = 'in_tune'
        return info

    def _empty_result(self) -> dict:
        return {
            'note': '—',
            'octave': 0,
            'name_full': '—',
            'midi': 0,
            'cents': 0.0,
            'frequency': 0.0,
            'target_frequency': 0.0,
            'in_tune': False,
            'status': 'off',
        }

    def get_note_frequency(self, note_name: str, octave: int) -> float:
        """Get the frequency for a given note name and octave."""
        try:
            note_idx = self._note_names.index(note_name)
        except ValueError:
            raise ValueError(f"Unknown note name: {note_name}")
        midi = (octave + 1) * 12 + note_idx
        return self._frequencies.get(midi, 0.0)

    # ── Guitar-specific tuning presets ──

    STANDARD_TUNING = [
        ('E', 2), ('A', 2), ('D', 3), ('G', 3), ('B', 3), ('E', 4),
    ]
    DROP_D_TUNING = [
        ('D', 2), ('A', 2), ('D', 3), ('G', 3), ('B', 3), ('E', 4),
    ]
    OPEN_G_TUNING = [
        ('D', 2), ('G', 2), ('D', 3), ('G', 3), ('B', 3), ('D', 4),
    ]
    UKULELE_TUNING = [
        ('G', 4), ('C', 4), ('E', 4), ('A', 4),
    ]
    BASS_STANDARD_TUNING = [
        ('E', 1), ('A', 1), ('D', 2), ('G', 2),
    ]

    def get_tuning_frequencies(
        self, tuning: list[tuple[str, int]]
    ) -> list[dict]:
        """Return note info for each string in a tuning."""
        return [
            {
                'string': i + 1,
                'note': name,
                'octave': octave,
                'frequency': self.get_note_frequency(name, octave),
            }
            for i, (name, octave) in enumerate(tuning)
        ]

    def freq_to_tuning_info(self, frequency: float, tuning: list[tuple[str, int]]) -> dict:
        """Snap the detected frequency to the nearest instrument string in the tuning."""
        if frequency <= 0:
            return self._empty_result()
        
        string_infos = self.get_tuning_frequencies(tuning)
        
        best_diff = float('inf')
        best_string = None
        cents_diff = 0.0
        
        for info in string_infos:
            target_freq = info['frequency']
            diff = 1200 * math.log2(frequency / target_freq)
            if abs(diff) < best_diff:
                best_diff = abs(diff)
                best_string = info
                cents_diff = diff
                
        abs_cents = abs(cents_diff)
        if abs_cents < config.CENTS_IN_TUNE_THRESHOLD:
            status = 'in_tune'
        elif abs_cents < config.CENTS_CLOSE_THRESHOLD:
            status = 'close'
        else:
            status = 'off'
            
        midi = (best_string['octave'] + 1) * 12 + self._note_names.index(best_string['note'])
        
        return {
            'note': best_string['note'],
            'octave': best_string['octave'],
            'name_full': f"{best_string['note']}{best_string['octave']}",
            'string_idx': best_string['string'],
            'midi': midi,
            'cents': cents_diff,
            'frequency': frequency,
            'target_frequency': best_string['frequency'],
            'in_tune': abs_cents < config.CENTS_IN_TUNE_THRESHOLD,
            'status': status,
        }
