import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1]
url = "https://huggingface.co/levossadtchi/Scrawler-open/resolve/877ff5905a1d6fe4e2097d78c97046040ee15eae/"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(item):
    name, checksum = item
    path = root / ".runtime/scrawler" / name
    if path.exists() and digest(path) == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    # Interrupted transfers (including curl 18) are not retried by --retry.
    # Resume the same pinned revision, then verify the entire file before use.
    for attempt in range(6):
        resume = temp.exists() and temp.stat().st_size > 0
        if resume and digest(temp) == checksum:
            break
        cmd = [
            "curl",
            "--http1.1",
            "-fsSL",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "1024",
            "--speed-time",
            "50",
        ]
        if resume:
            cmd.extend(["--continue-at", "-"])
        result = subprocess.run([*cmd, url + name, "-o", str(temp)])
        if result.returncode == 0:
            if digest(temp) == checksum:
                break
            temp.unlink(missing_ok=True)
            if not resume:
                raise ValueError(f"SHA256 mismatch for {name}")
        elif result.returncode in (33, 36) and resume:
            # A server ignoring Range requires a fresh download.
            temp.unlink(missing_ok=True)
        elif result.returncode not in (6, 7, 16, 18, 22, 28, 35, 52, 55, 56, 92):
            result.check_returncode()
        if attempt < 5:
            time.sleep(min(2**attempt, 8))
    else:
        raise RuntimeError(
            f"Загрузка {name} прервана. Повторите установку для продолжения."
        )
    temp.replace(path)
    print(name, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                download,
                json.loads((root / "scripts/weights.json").read_text()).items(),
            )
        )
