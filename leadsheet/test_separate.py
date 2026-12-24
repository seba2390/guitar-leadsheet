"""Fetching links: when the browser's sign-in is used, and what yt-dlp needs beside it."""
import re
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from leadsheet import separate


class DownloadError(Exception):
    pass


def fake_yt_dlp(answer):
    """A yt_dlp whose extract_info gives `answer(opts)`; the options of each call are in `calls`."""
    calls = []

    class YoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def extract_info(self, url, download):
            calls.append(self.opts)
            return answer(self.opts)

    module = types.SimpleNamespace(YoutubeDL=YoutubeDL, utils=types.SimpleNamespace(DownloadError=DownloadError))
    return mock.patch.dict(sys.modules, {"yt_dlp": module}), calls


class Links(unittest.TestCase):
    def test_signs_in_only_when_asked(self):
        def answer(opts):
            if "cookiesfrombrowser" not in opts:
                raise DownloadError("Sign in to confirm you're not a bot")
            return {"title": "Song"}

        patch, calls = fake_yt_dlp(answer)
        with patch:
            self.assertEqual(separate.link_info("https://youtu.be/x", "firefox"), {"title": "Song"})
            self.assertEqual([c.get("cookiesfrombrowser") for c in calls], [None, ("firefox",)])
            with self.assertRaises(DownloadError):  # no browser to sign in with
                separate.link_info("https://youtu.be/x")

    def test_no_sign_in_when_not_asked(self):
        patch, calls = fake_yt_dlp(lambda opts: {"title": "Song"})
        with patch:
            separate.link_info("https://youtu.be/x", "firefox")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("cookiesfrombrowser", calls[0])

    def test_engine_can_solve_youtubes_challenges(self):
        # Signed in, YouTube gives only pictures ("Requested format is not available")
        # without yt-dlp's solver (extra "default") and a JavaScript runtime ("deno").
        listed = (Path(__file__).parent.parent / "requirements.txt").read_text(encoding="utf-8")
        extras = re.search(r"^yt-dlp\[([^\]]+)\]", listed, re.M)
        self.assertIsNotNone(extras)
        self.assertLessEqual({"default", "deno"}, set(extras.group(1).split(",")))


if __name__ == "__main__":
    unittest.main()
