import itertools
import unittest
from types import SimpleNamespace

from hand_detector import count_fingers, get_finger_states
from music_theory import build_scale, get_gesture_value, get_notes


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class GestureTests(unittest.TestCase):
    def test_all_finger_patterns(self):
        expected = {
            (0, 1, 0, 0, 0): 0,
            (0, 1, 1, 0, 0): 1,
            (0, 1, 1, 1, 0): 2,
            (0, 1, 1, 1, 1): 3,
            (1, 1, 1, 1, 1): 4,
            (0, 1, 0, 0, 1): 5,
            (1, 0, 0, 0, 1): 6,
            (1, 0, 0, 0, 0): 7,
        }
        for pattern in itertools.product((False, True), repeat=5):
            for limit in (6, 7):
                with self.subTest(pattern=pattern, limit=limit):
                    value = expected.get(pattern)
                    if value is not None and value > limit:
                        value = None
                    self.assertEqual(get_gesture_value(dict(zip(FINGERS, pattern)), limit), value)

    def test_synthetic_landmarks_for_both_hands(self):
        for label, thumb_x in (("Left", 0.8), ("Right", 0.2)):
            with self.subTest(hand=label):
                landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
                landmarks[4].x = thumb_x
                landmarks[8].y = 0.2
                landmarks[16].y = 0.2
                states = get_finger_states(SimpleNamespace(landmark=landmarks), label)
                self.assertEqual(states, dict(zip(FINGERS, (True, True, False, True, False))))
                self.assertEqual(count_fingers(states), 3)


class MusicTheoryTests(unittest.TestCase):
    def test_major_and_minor_scales(self):
        self.assertEqual([n["midi"] for n in build_scale("C", "major")], [60, 62, 64, 65, 67, 69, 71])
        self.assertEqual([n["midi"] for n in build_scale("A", "minor")], [69, 71, 72, 74, 76, 77, 79])

    def test_octave_crossing(self):
        notes = get_notes(build_scale("C", "major"), 6, 2)
        self.assertEqual((notes["first_midi"], notes["second_midi"]), (71, 74))
        self.assertEqual(notes["second_name"], "D5")

    def test_octave_interval_and_single_notes(self):
        scale = build_scale("F#", "minor", 3)
        for degree in range(7):
            with self.subTest(degree=degree):
                self.assertEqual(get_notes(scale, degree, 7)["second_midi"], scale[degree]["midi"] + 12)
                for interval in (None, 0):
                    self.assertIsNone(get_notes(scale, degree, interval)["second_midi"])
        self.assertIsNone(get_notes(scale, None, 7))

    def test_invalid_scale(self):
        with self.assertRaises(ValueError):
            build_scale("H", "major")
        with self.assertRaises(ValueError):
            build_scale("C", "invalid")
