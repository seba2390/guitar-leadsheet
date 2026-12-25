import unittest

from leadsheet.notes.ensemble import merge


def note(start, pitch, distorted=False, guitar=True, **more):
    return {"start": start, "end": start + 0.5, "pitch": pitch, "distorted": distorted, "guitar": guitar, **more}


def heard(notes):
    return [(n["start"], n["pitch"]) for n in notes]


class Merge(unittest.TestCase):
    def test_the_network_alone(self):
        sure, faint = [note(1, 60)], [note(1, 60), note(2, 64)]
        self.assertEqual(heard(merge(sure, faint, faint, [])), [(1, 60)])

    def test_a_faint_note_needs_a_second_listener(self):
        faint = [note(1, 60), note(2, 64), note(3, 67)]
        got = merge([], [], faint, [note(1.04, 60), note(2, 65), note(3.2, 67)])
        self.assertEqual(heard(got), [(1, 60)])  # another pitch, or 0.2 seconds off, is another note

    def test_a_likely_note_may_be_on_any_instrument(self):
        piano = [note(1, 60, guitar=False)]
        self.assertEqual(heard(merge([], [note(1, 60), note(2, 64)], [], piano)), [(1, 60)])
        self.assertEqual(merge([], [], [note(1, 60)], piano), [])

    def test_distorted_guitar_is_left_to_muscriptor(self):
        second = [note(1, 40, True), note(2, 47, True)]
        self.assertEqual(heard(merge([note(5, 60)], [], [], second)), [(1, 40), (2, 47), (5, 60)])
        clean = [{**n, "distorted": False} for n in second]
        self.assertEqual(heard(merge([note(5, 60)], [], [], clean)), [(5, 60)])

    def test_no_note_twice(self):
        n = [note(1, 60, True, conf=0.9)]
        self.assertEqual(merge(n, n, n, [note(1.03, 60, True)]), n)


if __name__ == "__main__":
    unittest.main()
