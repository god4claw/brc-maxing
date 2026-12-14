import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1]
url = "https://huggingface.co/levossadtchi/Scrawler-open/resolve/877ff5905a1d6fe4e2097d78c97046040ee15eae/"


def download(item):
    name, checksum = item
    path = root / ".runtime/scrawler" / name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", url + name, "-o", str(temp)], check=True
    )
    if hashlib.sha256(temp.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"SHA256 mismatch for {name}")
    temp.replace(path)
    print(name, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                download,
                json.loads((root / "scripts/weights.json").read_text()).items(),
            )
        )
