import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# Load the original synth with an isolated mock: no audio device or
# sounddevice/PortAudio installation is needed for offline rendering tests.
spec = importlib.util.spec_from_file_location(
    "offline_synth", Path(__file__).resolve().parents[1] / "audio" / "synth.py"
)
synth_module = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"sounddevice": MagicMock()}):
    spec.loader.exec_module(synth_module)


class SynthTests(unittest.TestCase):
    def test_midi_frequency(self):
        synth = synth_module.BasicSynth
        self.assertAlmostEqual(synth.midi_to_frequency(69), 440.0)
        self.assertAlmostEqual(synth.midi_to_frequency(81), 880.0)
        self.assertAlmostEqual(synth.midi_to_frequency(57), 220.0)

    def test_all_presets_render_and_release(self):
        frames = 512
        rate = 8000
        for preset, config in synth_module.PRESETS.items():
            with self.subTest(preset=preset):
                synth = synth_module.BasicSynth(preset=preset, sample_rate=rate)
                try:
                    output = np.zeros((frames, 2), dtype=np.float32)
                    synth.set_notes([60, 67])
                    synth._audio_callback(output, frames, None, None)
                    self.assertTrue(np.isfinite(output).all())
                    self.assertGreater(np.max(np.abs(output)), 0)
                    self.assertLessEqual(np.max(np.abs(output)), 1)
                    np.testing.assert_array_equal(output[:, 0], output[:, 1])
                    synth.set_notes([])
                    blocks = int(config["release"] * rate / frames) + 3
                    for _ in range(blocks):
                        synth._audio_callback(output, frames, None, None)
                    self.assertFalse(synth._voices)
                    self.assertLess(np.max(np.abs(output)), 1e-5)
                finally:
                    synth.close()
