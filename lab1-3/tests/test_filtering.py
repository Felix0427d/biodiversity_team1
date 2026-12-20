import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

LABS_DIR = Path(__file__).resolve().parent.parent
ROOT = LABS_DIR.parent
sys.path.insert(0, str(LABS_DIR))

from filtering import bandpass_coefficients, preprocess_signal
from lab3.W4A import compute_features, detect_segments, sliding_frames

sys.path.insert(0, str(ROOT / "sitelle-version-felix" / "lab3"))
import W4D


class BandpassTests(unittest.TestCase):
    def test_frequency_response_at_both_recording_rates(self):
        for fs in (44100, 48000):
            with self.subTest(fs=fs):
                coefficients = bandpass_coefficients(fs)
                n = np.arange(len(coefficients))

                def gain(frequency):
                    return abs(np.sum(coefficients * np.exp(-2j * np.pi * frequency * n / fs)))

                self.assertGreater(gain(500), 0.9)
                self.assertGreater(gain(3000), 0.99)
                self.assertLess(gain(100), 0.01)
                self.assertLess(gain(8000), 0.01)

    def test_dc_and_short_signals(self):
        self.assertEqual(preprocess_signal(np.ones(20), 44100).shape, (20,))
        np.testing.assert_allclose(preprocess_signal(np.ones(20), 44100), 0)
        with self.assertRaises(ValueError):
            preprocess_signal([], 44100)
        with self.assertRaises(ValueError):
            bandpass_coefficients(13000)

    def test_detection_rejects_out_of_band_burst(self):
        fs = 44100
        t = np.arange(fs) / fs
        active = (t >= 0.3) & (t < 0.6)
        in_band = 0.3 * np.sin(2 * np.pi * 3000 * t) * active
        out_of_band = 0.3 * np.sin(2 * np.pi * 100 * t) * active

        def detect(signal):
            frames, times = sliding_frames(preprocess_signal(signal, fs), fs)
            _, rms, _ = compute_features(frames)
            return detect_segments(times, rms, 0.05)

        segments = detect(in_band)
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0][0], 0.3, delta=0.03)
        self.assertAlmostEqual(segments[0][1], 0.6, delta=0.03)
        self.assertEqual(detect(out_of_band), [])

    def test_minimalist_detection_uses_filtered_signal(self):
        fs = 44100
        t = np.arange(fs) / fs
        active = (t >= 0.3) & (t < 0.6)
        signal = (0.3 * np.sin(2 * np.pi * 3000 * t)
                  + 0.3 * np.sin(2 * np.pi * 100 * t)) * active
        with patch.object(W4D, "read_mono", return_value=(signal, fs, 16, 1)):
            filtered, rate, segments = W4D.detect_events("test.wav")
        self.assertEqual(rate, fs)
        self.assertEqual(len(segments), 1)
        np.testing.assert_allclose(filtered, preprocess_signal(signal, fs))

        with patch.object(W4D, "read_mono", return_value=(np.zeros(fs), fs, 16, 1)):
            with self.assertRaisesRegex(ValueError, "No events detected"):
                W4D.detect_events("silent.wav")


if __name__ == "__main__":
    unittest.main()
