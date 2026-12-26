"""Run one training or preparation command with a disk reserve on the workspace and temporary filesystems.

python -m experiments.expanded.guard python -m benchmark.run --passages
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile


def check_space(path, margin):
    total, _, free = shutil.disk_usage(path)
    gib = 1024 ** 3
    reserve = max(50 * gib, total // 10) + margin * gib
    if free < reserve:
        raise OSError(f"{path}: only {free / gib:.1f} GiB free, need {reserve / gib:.1f} GiB")


def main(command):
    if not command:
        raise SystemExit(__doc__)
    paths = (os.getcwd(), tempfile.gettempdir())
    for path in paths:
        check_space(path, 30)
    with subprocess.Popen(command, start_new_session=True) as job:
        try:
            while job.poll() is None:
                for path in paths:
                    check_space(path, 10)
                try:
                    job.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if job.poll() is None:
                os.killpg(job.pid, signal.SIGTERM)
        return job.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
