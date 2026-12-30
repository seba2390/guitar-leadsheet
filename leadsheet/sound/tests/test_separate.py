"""Fetching links: when the browser's sign-in is used, and what yt-dlp needs beside it. And putting the separated
stretches of a song together again."""
import re
import tempfile
import time
import unittest
from http.cookiejar import Cookie, CookieJar
from pathlib import Path
from unittest import mock

from yt_dlp.utils import DownloadError

from leadsheet.sound import separate


BOT = "Sign in to confirm you're not a bot"


def cookie(domain, name="sid", value="1"):
    return Cookie(0, name, value, None, False, domain, True, True, "/", True, True,
                  int(time.time()) + 9999, False, None, None, {})


class Site:
    """Stands in for yt-dlp's network and for the browser. `answer(names)` gets the cookies
    sent, as {name: value}, and gives the info or raises."""

    def __init__(self, answer, browser=()):
        self.answer, self.browser = answer, browser
        self.asked, self.browser_reads = [], 0

    def __enter__(self):
        site = self

        class YoutubeDL:
            def __init__(self, opts):
                self.opts, self.cookiejar = opts, CookieJar()
                if "cookiesfrombrowser" in opts:
                    site.browser_reads += 1
                    for c in site.browser:
                        self.cookiejar.set_cookie(c)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def extract_info(self, url, download):
                sent = {c.name: c.value for c in self.cookiejar}
                site.asked.append(sent)
                info = site.answer(sent)
                if download:
                    Path(self.prepare_filename(info)).write_text(str(sent))
                return info

            def prepare_filename(self, info):
                return self.opts["outtmpl"].replace("%(ext)s", "m4a")

        self.patch = mock.patch("yt_dlp.YoutubeDL", YoutubeDL)
        self.patch.start()
        return self

    def __exit__(self, *_):
        self.patch.stop()


def needs(value):
    """A site that wants the cookie `sid` to be `value`."""
    def answer(sent):
        if sent.get("sid") != value:
            raise DownloadError(BOT)
        return {"title": "Song"}
    return answer


URL = "https://youtu.be/x"


class Links(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.keep = self.dir / "settings" / "sign-in.txt"

    def test_no_sign_in_when_not_asked(self):
        with Site(lambda sent: {"title": "Song"}) as site:
            separate.link_info(URL, separate.SignIn("brave", self.keep))
        self.assertEqual((site.asked, site.browser_reads), ([{}], 0))
        self.assertFalse(self.keep.exists())

    def test_without_a_browser_the_refusal_is_told(self):
        with Site(needs("1")), self.assertRaises(DownloadError):
            separate.link_info(URL)

    def test_browser_is_read_once_a_song(self):
        with Site(needs("1"), [cookie(".youtube.com")]) as site:
            sign_in = separate.SignIn("brave")
            separate.link_info(URL, sign_in)
            separate.download(URL, self.dir, sign_in)
        self.assertEqual(site.browser_reads, 1)

    def test_browser_is_read_once_even_when_it_does_not_help(self):
        with Site(needs("other"), [cookie(".youtube.com")]) as site:
            sign_in = separate.SignIn("brave")
            for _ in range(2):
                with self.assertRaises(DownloadError):
                    separate.link_info(URL, sign_in)
        self.assertEqual(site.browser_reads, 1)
        self.assertFalse(self.keep.exists())

    def test_other_errors_do_not_read_the_browser(self):
        def gone(sent):
            raise DownloadError("Video unavailable")
        with Site(gone) as site, self.assertRaises(DownloadError):
            separate.link_info(URL, separate.SignIn("brave", self.keep))
        self.assertEqual(site.browser_reads, 0)

    def test_remembered_for_the_next_song(self):
        cookies = [cookie(".youtube.com"), cookie(".instagram.com", "ig"), cookie(".bank.com", "secret"),
                   cookie(".notyoutube.com", "other")]
        with Site(needs("1"), cookies) as site:
            separate.link_info(URL, separate.SignIn("brave", self.keep))
            separate.link_info(URL, separate.SignIn("brave", self.keep))
        self.assertEqual(site.browser_reads, 1)
        self.assertEqual(site.asked[-1], {"sid": "1", "ig": "1"})  # only the two sites
        self.assertNotIn("secret", self.keep.read_text())
        self.assertEqual(self.keep.stat().st_mode & 0o777, 0o600)
        self.assertEqual([p.name for p in self.keep.parent.iterdir()], ["sign-in.txt"])

    def test_expired_copy_is_replaced(self):
        with Site(needs("1"), [cookie(".youtube.com")]):
            separate.link_info(URL, separate.SignIn("brave", self.keep))
        with Site(needs("2"), [cookie(".youtube.com", value="2")]) as site:
            separate.link_info(URL, separate.SignIn("brave", self.keep))
            separate.link_info(URL, separate.SignIn("brave", self.keep))
        self.assertEqual(site.browser_reads, 1)

    def test_broken_copy_is_ignored(self):
        self.keep.parent.mkdir()
        self.keep.write_text("not cookies")
        with Site(needs("1"), [cookie(".youtube.com")]) as site:
            separate.link_info(URL, separate.SignIn("brave", self.keep))
        self.assertEqual(site.browser_reads, 1)

    def test_signs_in_for_a_video_without_sound(self):
        with Site(lambda sent: {"title": "Reel"}, [cookie(".instagram.com")]) as site, \
                mock.patch.object(separate, "has_sound", lambda path: "sid" in path.read_text()):
            path = separate.download(URL, self.dir, separate.SignIn("brave"))
            self.assertIn("sid", path.read_text())
        self.assertEqual(site.browser_reads, 1)

    def test_engine_can_solve_youtubes_challenges(self):
        # Signed in, YouTube gives only pictures ("Requested format is not available")
        # without yt-dlp's solver (extra "default") and a JavaScript runtime ("deno").
        listed = (Path(__file__).parents[3] / "requirements.txt").read_text(encoding="utf-8")
        extras = re.search(r"^yt-dlp\[([^\]]+)\]", listed, re.M)
        self.assertIsNotNone(extras)
        self.assertLessEqual({"default", "deno"}, set(extras.group(1).split(",")))


class Overlapped(unittest.TestCase):
    def test_the_stretches_make_the_whole_song(self):
        import torch

        class Net:
            """Gives half of what it hears to the first source, a third to the second, a sixth to the last."""
            segment, samplerate = 2, 400

            def __call__(self, x):
                return x[:, None] * torch.tensor([1 / 2, 1 / 3, 1 / 6])[:, None, None]

        for length in (300, 800, 5001):
            y = torch.randn(2, length)
            for together in (1, 3):
                parts = torch.tensor([[0.0, 1, 0], [1, 0, 1]])
                one, rest = separate._overlapped(Net(), y, parts, "cpu", together)
                self.assertLess(float((one - y / 3).abs().max()), 1e-5)
                self.assertLess(float((rest - y * 2 / 3).abs().max()), 1e-5)

    def test_a_song_does_without_the_guitar_by_itself_when_it_must(self):
        room = True
        with tempfile.TemporaryDirectory() as tmp:
            def demucs(mix, into, *_):
                into.mkdir(parents=True)
                for name in ("no_vocals.wav", separate.LOW):
                    (into / name).touch()
            with mock.patch.object(separate, "_demucs", demucs), \
                    mock.patch.object(separate, "_only_guitar", side_effect=OSError("offline")) as tried, \
                    mock.patch.object(separate, "_clean_guitar", side_effect=OSError("offline")) as cleaner, \
                    mock.patch.object(separate, "roomy", lambda device: device != "cpu" and room):
                guitar = separate.separate(Path(tmp) / "mix.wav", Path(tmp) / "stems")["guitar"]
                self.assertTrue(tried.called and guitar.exists() and not cleaner.called)
                self.assertIsNone(separate.alone(guitar))
                (guitar.with_name(separate.ALONE)).touch()
                self.assertEqual(separate.alone(guitar).name, separate.ALONE)
                separate.separate(Path(tmp) / "mix.wav", Path(tmp) / "stems", device="cpu")
                self.assertFalse(cleaner.called)  # it would take too long there
                separate.separate(Path(tmp) / "mix.wav", Path(tmp) / "stems", device="mps")
                self.assertEqual(cleaner.call_count, 1)
                room = False  # a Mac with little memory
                separate.separate(Path(tmp) / "mix.wav", Path(tmp) / "stems", device="mps")
                self.assertEqual(cleaner.call_count, 1)
                self.assertIsNone(separate.clean(guitar))

    def test_the_guitar_is_heard_in_what_stem_fission_leaves(self):
        """As loud as it is there: turned down to 1 it is another sound."""
        import numpy as np
        import soundfile as sf
        import torch
        from leadsheet.sound import fission
        y = np.random.default_rng(0).uniform(-1, 1, (fission.RATE, 2)).astype(np.float32)
        shares = torch.tensor([.5, .25, 1.5, -.75])[:, None, None]  # drums, bass, other, vocals
        heard = []

        def guitar(source, path, device):
            heard.append(sf.read(str(source), dtype="float32")[0])
            Path(path).touch()
        with tempfile.TemporaryDirectory() as tmp:
            mix = Path(tmp) / "mix.wav"
            sf.write(str(mix), y, fission.RATE, subtype="FLOAT")
            with mock.patch.object(fission, "separate", lambda x, device: shares * x), \
                    mock.patch.object(separate, "_only_guitar", guitar):
                separate._clean_guitar(mix, Path(tmp) / separate.CLEAN, "cpu")
            np.testing.assert_allclose(heard[0], 1.5 * y, atol=1e-6)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), [separate.CLEAN, "mix.wav"])


class Fission(unittest.TestCase):
    def test_the_stretches_make_the_whole_song(self):
        import torch
        from leadsheet.sound import fission

        class Encoder(torch.nn.Module):
            def forward(self, y):
                return y

        class Separator(torch.nn.Module):
            def forward(self, y, told):
                return y[:, None] * torch.tensor([1 / 2, 1 / 3, 1 / 6, 0])[:, None, None]

        with mock.patch.object(fission, "networks", lambda: (Encoder(), Separator())):
            for seconds in (.5, 3, 8, 19.3):
                y = torch.randn(2, int(seconds * fission.RATE))
                for shift in (fission.LENGTH // 2, fission.SHIFT):
                    drums, _, _, vocals = fission.separate(y, "cpu", shift)
                    self.assertLess(float((drums - y / 2).abs().max()), 1e-5)
                    self.assertEqual(float(vocals.abs().max()), 0)

    def test_the_networks_run(self):
        """With no training: that every part fits the next, for a stretch shorter than the rest too."""
        import torch
        from leadsheet.sound import fission
        torch.manual_seed(0)
        with mock.patch.object(fission, "LAYERS", 3), torch.inference_mode():
            encoder, separator = fission.Encoder(), fission.Separator()
            y = torch.randn(1, 2, fission.RATE)
            out = separator(torch.nn.functional.pad(y, (0, fission.RATE)), encoder(y))
        self.assertEqual(out.shape, (1, 4, 2, 2 * fission.RATE))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
