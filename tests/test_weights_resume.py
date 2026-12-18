import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import weights


class ResumeTest(unittest.TestCase):
    def test_partial_transfer(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(weights, "root", Path(folder)),
        ):
            path = Path(folder) / ".runtime/scrawler/one.pt"

            def mock(cmd):
                part = Path(cmd[-1])
                if not part.exists():
                    part.write_bytes(b"abc")
                    return subprocess.CompletedProcess(cmd, 18)
                self.assertIn("--continue-at", cmd)
                self.assertFalse(path.exists())
                part.write_bytes(part.read_bytes() + b"de")
                return subprocess.CompletedProcess(cmd, 0)

            with (
                patch.object(weights.subprocess, "run", mock),
                patch.object(weights.time, "sleep"),
            ):
                weights.download(("one.pt", hashlib.sha256(b"abcde").hexdigest()))
            self.assertEqual(path.read_bytes(), b"abcde")
            self.assertFalse(path.with_suffix(".part").exists())

    def test_digest_required(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(weights, "root", Path(folder)),
        ):

            def mock(cmd):
                Path(cmd[-1]).write_bytes(b"wrong")
                return subprocess.CompletedProcess(cmd, 0)

            with (
                patch.object(weights.subprocess, "run", mock),
                self.assertRaises(ValueError),
            ):
                weights.download(("one.pt", hashlib.sha256(b"ok").hexdigest()))
            self.assertFalse((Path(folder) / ".runtime/scrawler/one.pt").exists())
