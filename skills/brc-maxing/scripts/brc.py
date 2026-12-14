"""Portable skill entry point. Leave the caller's working directory intact."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main(argv):
    if not (ROOT / "app/cli.py").is_file():
        sys.exit("Установите навык через brc.py skill из репозитория brc-maxing.")
    env = dict(os.environ, PYTHONUTF8="1")
    if argv and argv[0] in ("install", "doctor", "start", "test", "repair-math"):
        return subprocess.call([sys.executable, str(ROOT / "brc.py"), *argv], env=env)
    if not PY.is_file():
        sys.exit("Запустите brc.py install с Python 3.12")
    if len(argv) >= 2 and argv[0] == "--device":
        env["SCRAWLER_DEVICE"] = argv[1]
        argv = argv[2:]
    cmd = "import sys; sys.path.insert(0,sys.argv.pop(1)); from app.cli import main; main()"
    return subprocess.call([str(PY), "-c", cmd, str(ROOT), *argv], env=env)


if __name__ == "__main__":
    # Windows may pipe through a legacy code page before PYTHONUTF8 reaches subprocesses.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
