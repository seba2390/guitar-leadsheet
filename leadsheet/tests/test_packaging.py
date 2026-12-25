import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[2]
PACKAGES = sorted(p.parent.name for p in (ROOT / "leadsheet").glob("*/__init__.py") if p.parent.name != "tests")


class Packaging(unittest.TestCase):
    """The app ships a copy of the engine: nothing may be missing from it."""

    @unittest.skipIf(sys.platform == "win32", "a shell script")
    def test_the_copy_runs_by_itself(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([ROOT / "app/script/copy-engine.sh", folder], check=True)
            copied = Path(folder) / "leadsheet"
            self.assertEqual([p for p in copied.rglob("*") if "test" in p.name], [])
            theirs = {p.relative_to(ROOT / "leadsheet") for p in (ROOT / "leadsheet").rglob("*.py") if "tests" not in p.parts}
            self.assertEqual({p.relative_to(copied) for p in copied.rglob("*.py")}, theirs)
            data = {p.name for p in (ROOT / "leadsheet/data").iterdir() if not p.name.startswith(".")}
            self.assertEqual({p.name for p in (copied / "data").iterdir()}, data)
            names = ["leadsheet." + ".".join(p.with_suffix("").parts) for p in sorted(theirs) if p.name not in ("__init__.py", "__main__.py")]
            say = f"import {', '.join(names)}; print(leadsheet.__file__)"
            out = subprocess.run([sys.executable, "-c", say], cwd=folder, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue(Path(out.stdout.strip()).samefile(copied / "__init__.py"))

    def test_the_linux_packages_list_every_folder(self):
        listed = (ROOT / "app/Cargo.toml").read_text(encoding="utf-8")
        for name in PACKAGES:
            self.assertEqual(listed.count(f"\"../leadsheet/{name}/*.py\""), 2, name)  # .deb and .rpm


if __name__ == "__main__":
    unittest.main()
