import unittest

from .ensemble import merge


def note(start, pitch, distorted=False, **more):
    return {"start": start, "end": start + 0.5, "pitch": pitch, "distorted": distorted, **more}


def heard(notes):
    return [(n["start"], n["pitch"]) for n in notes]


class Merge(unittest.TestCase):
    def test_the_network_alone(self):
        sure, faint = [note(1, 60)], [note(1, 60), note(2, 64)]
        self.assertEqual(heard(merge(sure, faint, [], [])), [(1, 60)])

    def test_a_faint_note_needs_a_second_listener(self):
        faint = [note(1, 60), note(2, 64), note(3, 67)]
        got = merge([], faint, [note(1.04, 60)], [note(2, 65), note(3.2, 67)])
        self.assertEqual(heard(got), [(1, 60)])  # another pitch, or 0.2 seconds off, is another note

    def test_heard_in_the_recording_and_in_the_guitar(self):
        self.assertEqual(heard(merge([], [], [note(1, 60), note(2, 62)], [note(1.02, 60), note(3, 64)])), [(1.02, 60)])

    def test_distorted_guitar_is_left_to_muscriptor(self):
        mix = [note(1, 40, True), note(2, 47, True)]
        self.assertEqual(heard(merge([note(5, 60)], [note(5, 60)], mix, [])), [(1, 40), (2, 47), (5, 60)])
        self.assertEqual(heard(merge([note(5, 60)], [note(5, 60)], [{**n, "distorted": False} for n in mix], [])), [(5, 60)])

    def test_no_note_twice(self):
        n = [note(1, 60, True, conf=0.9)]
        got = merge(n, n, [note(1.03, 60, True)], [note(0.98, 60, True)])
        self.assertEqual(got, n)


if __name__ == "__main__":
    unittest.main()
