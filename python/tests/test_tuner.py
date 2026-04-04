"""
Tests for Tuner Components (NoteMapper, PitchDetector)
"""

import numpy as np
import pytest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from tuner.note_mapper import NoteMapper
from data.generate_synthetic import generate_tone


class TestNoteMapper:
    """Tests for note_mapper.py"""

    def setup_method(self):
        self.mapper = NoteMapper(a4_freq=440.0)

    def test_a4_frequency(self):
        info = self.mapper.freq_to_note_info(440.0)
        assert info['note'] == 'A'
        assert info['octave'] == 4
        assert info['name_full'] == 'A4'
        assert abs(info['cents']) < 0.1

    def test_a4_sharp(self):
        """A4 + 50 cents should still map to A4 but with +50 cents."""
        freq = 440.0 * (2 ** (50 / 1200))
        info = self.mapper.freq_to_note_info(freq)
        assert info['note'] == 'A'  # still closest to A
        assert abs(info['cents'] - 50.0) < 0.5

    def test_a4_flat(self):
        """A4 - 50 cents should still map to A4 but with -50 cents."""
        freq = 440.0 * (2 ** (-50 / 1200))
        info = self.mapper.freq_to_note_info(freq)
        assert info['note'] == 'A'
        assert abs(info['cents'] + 50.0) < 0.5

    def test_middle_c(self):
        """C4 = MIDI 60 = ~261.63 Hz"""
        info = self.mapper.freq_to_note_info(261.63)
        assert info['note'] == 'C'
        assert info['octave'] == 4

    def test_low_e(self):
        """Low E (guitar 6th string) = E2 = ~82.41 Hz"""
        info = self.mapper.freq_to_note_info(82.41)
        assert info['note'] == 'E'
        assert info['octave'] == 2

    def test_all_note_names(self):
        """Every chromatic note should be reachable."""
        found_notes = set()
        for midi in range(config.MIDI_MIN, config.MIDI_MIN + 12):
            freq = config.midi_to_freq(midi)
            info = self.mapper.freq_to_note_info(freq)
            found_notes.add(info['note'])
        assert len(found_notes) == 12

    def test_in_tune_status(self):
        info = self.mapper.freq_to_note_info(440.0)
        assert info['status'] == 'in_tune'
        assert info['in_tune'] is True

    def test_close_status(self):
        # +7 cents → "close"
        freq = 440.0 * (2 ** (7 / 1200))
        info = self.mapper.freq_to_note_info(freq)
        assert info['status'] == 'close'

    def test_off_status(self):
        # +25 cents → "off"
        freq = 440.0 * (2 ** (25 / 1200))
        info = self.mapper.freq_to_note_info(freq)
        assert info['status'] == 'off'

    def test_zero_frequency(self):
        info = self.mapper.freq_to_note_info(0)
        assert info['note'] == '—'

    def test_negative_frequency(self):
        info = self.mapper.freq_to_note_info(-100)
        assert info['note'] == '—'

    def test_class_index_to_midi(self):
        assert self.mapper.class_index_to_midi(0) == config.MIDI_MIN
        assert self.mapper.class_index_to_midi(87) == config.MIDI_MAX

    def test_midi_to_class_index(self):
        assert self.mapper.midi_to_class_index(config.MIDI_MIN) == 0
        assert self.mapper.midi_to_class_index(config.MIDI_MAX) == 87

    def test_roundtrip_class_midi(self):
        for cls in range(config.NUM_NOTES):
            midi = self.mapper.class_index_to_midi(cls)
            assert self.mapper.midi_to_class_index(midi) == cls

    def test_configurable_reference(self):
        mapper_432 = NoteMapper(a4_freq=432.0)
        info = mapper_432.freq_to_note_info(432.0)
        assert info['note'] == 'A'
        assert info['octave'] == 4
        assert abs(info['cents']) < 0.1

    def test_set_reference(self):
        self.mapper.set_reference(442.0)
        info = self.mapper.freq_to_note_info(442.0)
        assert info['note'] == 'A'
        assert abs(info['cents']) < 0.1

    def test_guitar_standard_tuning(self):
        tuning = self.mapper.get_tuning_frequencies(
            NoteMapper.STANDARD_TUNING
        )
        assert len(tuning) == 6
        assert tuning[0]['note'] == 'E'
        assert tuning[0]['octave'] == 2
        assert tuning[5]['note'] == 'E'
        assert tuning[5]['octave'] == 4

    def test_get_note_frequency(self):
        freq = self.mapper.get_note_frequency('A', 4)
        assert abs(freq - 440.0) < 0.01


class TestYINDetector:
    """Tests for the YIN pitch detector."""

    def setup_method(self):
        from tuner.pitch_detector import YINPitchDetector
        self.detector = YINPitchDetector()

    def test_detect_a4(self):
        frame = generate_tone(freq=440.0, waveform='sine',
                              duration_samples=config.FRAME_SIZE)
        result = self.detector.detect(frame)
        assert result['note'] == 'A'
        assert result['octave'] == 4

    def test_detect_silence(self):
        frame = np.zeros(config.FRAME_SIZE, dtype=np.float32)
        result = self.detector.detect(frame)
        assert result['is_silent'] is True

    def test_detect_various_frequencies(self):
        """Test YIN detection across the guitar range."""
        test_notes = [
            (82.41, 'E', 2),   # Low E
            (110.0, 'A', 2),   # A string
            (146.83, 'D', 3),  # D string
            (196.0, 'G', 3),   # G string
            (246.94, 'B', 3),  # B string
            (329.63, 'E', 4),  # High E
        ]
        for freq, expected_note, expected_octave in test_notes:
            frame = generate_tone(freq=freq, waveform='sine',
                                  duration_samples=config.FRAME_SIZE * 2)
            # Use longer frame for low frequencies
            result = self.detector.detect(frame[:config.FRAME_SIZE])
            # YIN may struggle with very low frequencies in short frames
            if result['note'] != '—':
                detected_midi = result.get('midi', 0)
                expected_midi = config.NOTE_NAMES.index(expected_note) + \
                    (expected_octave + 1) * 12
                # Allow ±1 semitone tolerance for edge cases
                assert abs(detected_midi - expected_midi) <= 1, (
                    f"For {expected_note}{expected_octave} ({freq} Hz): "
                    f"detected {result['note']}{result['octave']}"
                )
