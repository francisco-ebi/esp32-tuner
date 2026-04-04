"""
Desktop Tuner Application

Pygame-based GUI that mirrors the ESP32-S3-Box-3 display:
  - Large note name + octave
  - Circular gauge showing cents deviation
  - Frequency readout
  - Color-coded tuning status (red → yellow → green)

Usage:
    python tuner_app.py --model ../saved_models/lightweight_int8.tflite
    python tuner_app.py --mode yin          # DSP-only mode (no model needed)
    python tuner_app.py --mode hybrid --model ../saved_models/lightweight_int8.tflite
"""

import argparse
import math
import os
import sys
import numpy as np

import config

try:
    import pygame
    import pygame.gfxdraw
except ImportError:
    pygame = None

from features.audio_capture import AudioCapture
from tuner.note_mapper import NoteMapper
from tuner.pitch_detector import NNPitchDetector, YINPitchDetector, HybridPitchDetector


# ── Display Constants ────────────────────────────────────
WINDOW_WIDTH = 480
WINDOW_HEIGHT = 360
FPS = 30

# Colors
BG_COLOR = config.COLOR_BG
TEXT_COLOR = config.COLOR_TEXT
GREEN = config.COLOR_IN_TUNE
YELLOW = config.COLOR_CLOSE
RED = config.COLOR_OFF
GAUGE_BG = (40, 40, 55)
GAUGE_TICK = (80, 80, 100)
NEEDLE_COLOR = (255, 255, 255)


class TunerApp:
    """
    Desktop tuner GUI using Pygame.

    Designed to match the layout that will appear on the ESP32's
    320×240 TFT display.
    """

    def __init__(
        self,
        detector,
        a4_freq: float = config.A4_FREQ,
    ):
        if pygame is None:
            raise RuntimeError(
                "pygame is not installed. Install with: pip install pygame"
            )

        self.detector = detector
        self.a4_freq = a4_freq

        # State
        self._current_result = None
        self._smoothed_cents = 0.0
        self._running = False

        # Smoothing (EMA)
        self._ema_alpha = 0.3  # lower = smoother
        
        # Instrument selector state
        self.instruments = {
            '1': ('Chromatic', None),
            '2': ('Guitar std', NoteMapper.STANDARD_TUNING),
            '3': ('Ukulele', NoteMapper.UKULELE_TUNING),
            '4': ('Bass', NoteMapper.BASS_STANDARD_TUNING)
        }
        self.active_instrument_key = '1'

    def run(self):
        """Main application loop."""
        pygame.init()
        pygame.display.set_caption("ESP32 Tuner — Python Prototype")

        screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        clock = pygame.time.Clock()

        # Fonts
        try:
            font_large = pygame.font.SysFont('Helvetica', 96, bold=True)
            font_medium = pygame.font.SysFont('Helvetica', 28)
            font_small = pygame.font.SysFont('Helvetica', 18)
        except Exception:
            font_large = pygame.font.Font(None, 96)
            font_medium = pygame.font.Font(None, 28)
            font_small = pygame.font.Font(None, 18)

        # Start audio capture
        audio = AudioCapture()
        audio.start()

        self._running = True

        try:
            while self._running:
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self._running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            self._running = False
                        elif event.unicode in self.instruments:
                            self.active_instrument_key = event.unicode
                            self._smoothed_cents = 0.0  # reset gauge on switch

                # Get audio frame and detect pitch
                frame = audio.get_frame_nonblocking()
                if frame is not None:
                    result = self.detector.detect(frame)
                    
                    if result and not result.get('is_silent') and result.get('frequency', 0) > 0:
                        if self.active_instrument_key != '1':
                            tuning = self.instruments[self.active_instrument_key][1]
                            freq = result['frequency']
                            nr = self.detector.note_mapper.freq_to_tuning_info(freq, tuning)
                            nr.update({k: result[k] for k in ['confidence', 'latency_ms', 'is_silent', 'method'] if k in result})
                            result = nr
                            
                    self._current_result = result

                    # Smooth cents
                    if result and not result.get('is_silent'):
                        cents = result.get('cents', 0)
                        self._smoothed_cents = (
                            self._ema_alpha * cents
                            + (1 - self._ema_alpha) * self._smoothed_cents
                        )

                # Draw
                screen.fill(BG_COLOR)
                self._draw_tuner(screen, font_large, font_medium, font_small)
                pygame.display.flip()

                clock.tick(FPS)

        finally:
            audio.stop()
            pygame.quit()

    def _draw_tuner(self, screen, font_large, font_medium, font_small):
        """Render the tuner display."""
        result = self._current_result
        cx = WINDOW_WIDTH // 2

        if result is None or result.get('is_silent') or result.get('note') == '—':
            # No signal
            self._draw_idle(screen, font_medium, cx, font_small)
            return

        note = result.get('name_full', '—')
        if 'string_idx' in result:
            note = f"{note} (S{result['string_idx']})"
            
        cents = self._smoothed_cents
        freq = result.get('frequency', 0)
        status = result.get('status', 'off')
        confidence = result.get('confidence', 0)
        latency = result.get('latency_ms', 0)

        # Status color
        if status == 'in_tune':
            color = GREEN
        elif status == 'close':
            color = YELLOW
        else:
            color = RED

        # ── Gauge (arc) ──
        gauge_cy = 160
        gauge_radius = 100
        self._draw_gauge(screen, cx, gauge_cy, gauge_radius, cents, color)

        # ── Note name (large) ──
        note_surface = font_large.render(note, True, color)
        note_rect = note_surface.get_rect(center=(cx, gauge_cy - 5))
        screen.blit(note_surface, note_rect)

        # ── Cents readout ──
        sign = '+' if cents >= 0 else ''
        cents_text = f"{sign}{cents:.1f} cents"
        cents_surface = font_medium.render(cents_text, True, TEXT_COLOR)
        cents_rect = cents_surface.get_rect(center=(cx, gauge_cy + 60))
        screen.blit(cents_surface, cents_rect)

        # ── Frequency ──
        freq_text = f"{freq:.1f} Hz"
        freq_surface = font_small.render(freq_text, True, (120, 120, 140))
        freq_rect = freq_surface.get_rect(center=(cx, gauge_cy + 90))
        screen.blit(freq_surface, freq_rect)

        # ── Status bar ──
        status_text = "✓ IN TUNE" if status == 'in_tune' else (
            "~ CLOSE" if status == 'close' else "✗ OFF"
        )
        status_surface = font_medium.render(status_text, True, color)
        status_rect = status_surface.get_rect(center=(cx, WINDOW_HEIGHT - 50))
        screen.blit(status_surface, status_rect)

        # ── Debug info & Mode ──
        dbg_text = f"Conf: {confidence:.2f}  Lat: {latency:.1f}ms"
        dbg_surface = font_small.render(dbg_text, True, (80, 80, 100))
        screen.blit(dbg_surface, (10, WINDOW_HEIGHT - 25))
        
        mode_text = f"Mode: {self.instruments[self.active_instrument_key][0]} (Keys 1-4)"
        mode_surface = font_small.render(mode_text, True, TEXT_COLOR)
        screen.blit(mode_surface, (10, 10))

    def _draw_gauge(self, screen, cx, cy, radius, cents, color):
        """Draw an arc gauge with a needle indicating cents deviation."""
        # Arc background (semicircle)
        arc_start = math.pi + math.pi / 6   # ~210°
        arc_end = -math.pi / 6               # ~-30° → 330°
        arc_span = arc_end - arc_start + 2 * math.pi  # total sweep

        # Draw tick marks
        for i in range(-50, 51, 10):
            frac = (i + 50) / 100  # 0..1
            angle = arc_start + frac * arc_span
            inner_r = radius - 8
            outer_r = radius + 2

            x1 = int(cx + inner_r * math.cos(angle))
            y1 = int(cy - inner_r * math.sin(angle))
            x2 = int(cx + outer_r * math.cos(angle))
            y2 = int(cy - outer_r * math.sin(angle))

            tick_color = GREEN if i == 0 else GAUGE_TICK
            width = 3 if i == 0 else 1
            pygame.draw.line(screen, tick_color, (x1, y1), (x2, y2), width)

        # Needle
        clamped_cents = max(-50, min(50, cents))
        frac = (clamped_cents + 50) / 100
        needle_angle = arc_start + frac * arc_span

        needle_len = radius - 15
        nx = int(cx + needle_len * math.cos(needle_angle))
        ny = int(cy - needle_len * math.sin(needle_angle))

        pygame.draw.line(screen, color, (cx, cy), (nx, ny), 3)

        # Center dot
        pygame.draw.circle(screen, color, (cx, cy), 6)

    def _draw_idle(self, screen, font, cx, font_small):
        """Draw 'waiting for signal' state."""
        text = "♪ Play a note..."
        surface = font.render(text, True, (100, 100, 120))
        rect = surface.get_rect(center=(cx, WINDOW_HEIGHT // 2))
        screen.blit(surface, rect)
        
        mode_text = f"Mode: {self.instruments[self.active_instrument_key][0]} (Keys 1-4)"
        mode_surface = font_small.render(mode_text, True, TEXT_COLOR)
        screen.blit(mode_surface, (10, 10))


def main():
    parser = argparse.ArgumentParser(description='Desktop Tuner Application')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to trained model (.keras or .tflite)')
    parser.add_argument('--mode', type=str, default='nn',
                        choices=['nn', 'yin', 'hybrid'],
                        help='Detection mode')
    parser.add_argument('--a4', type=float, default=config.A4_FREQ,
                        help='A4 reference frequency (Hz)')

    args = parser.parse_args()

    note_mapper = NoteMapper(a4_freq=args.a4)

    # Create detector
    if args.mode == 'yin':
        detector = YINPitchDetector(note_mapper=note_mapper)
        print("Using YIN (DSP) pitch detection")
    elif args.mode == 'hybrid':
        if not args.model:
            print("Error: --model is required for hybrid mode")
            sys.exit(1)
        detector = HybridPitchDetector(args.model, note_mapper=note_mapper)
        print(f"Using Hybrid (NN + YIN) pitch detection")
    else:
        if not args.model:
            print("Error: --model is required for NN mode")
            print("Use --mode yin for model-free operation")
            sys.exit(1)
        detector = NNPitchDetector(args.model, note_mapper=note_mapper)
        print(f"Using NN pitch detection: {args.model}")

    print(f"A4 reference: {args.a4} Hz")
    print("Starting tuner... (press ESC to quit)")

    app = TunerApp(detector, a4_freq=args.a4)
    app.run()


if __name__ == '__main__':
    main()
