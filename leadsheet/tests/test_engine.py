import platform
import unittest
from unittest import mock

import audioread

from leadsheet import engine


class Threads(unittest.TestCase):
    def test_nothing_is_started_once_the_threads_are_at_work(self):
        """A program started beside them can hang a Mac, so what libraries ask by starting one has been asked before."""
        engine._ask_before_the_threads()
        with mock.patch("subprocess.Popen", side_effect=AssertionError("started a program")):
            self.assertTrue(audioread.available_backends())
            platform.processor()


if __name__ == "__main__":
    unittest.main()
