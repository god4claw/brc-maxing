"""Select the diffusion device before importing Scrawler."""

from pathlib import Path
from functools import lru_cache
import os
import torch


@lru_cache(maxsize=1)
def configure():
    selected = os.environ.get("SCRAWLER_DEVICE", "auto").lower()
    available = ["cpu"]
    if torch.backends.mps.is_available():
        available.insert(0, "mps")
    if torch.cuda.is_available():
        available.insert(0, "cuda")
    if selected == "auto":
        selected = available[0]
    if selected not in available:
        raise RuntimeError(
            f"Устройство {selected} недоступно. Доступны {', '.join(available)}. Выберите --device cpu или установите подходящую сборку PyTorch."
        )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    os.environ["SCRAWLER_DEVICE"] = selected
    return selected


if __name__ == "__main__":
    import hashlib
    import json

    root = Path(__file__).resolve().parents[1]
    print("PyTorch", torch.__version__, "·", configure())
    paths = {
        root / ".runtime/scrawler" / k: v
        for k, v in json.loads((root / "scripts/weights.json").read_text()).items()
    }
    paths[root / "models/joins-v1.pt"] = (
        "b67a14fc250b453a50092784554104069af05f7cc7eba0e4e3ba3032d9cb244a"
    )
    for f, sha in paths.items():
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"Проверьте установку файла {f}")
    from . import ink
    from .joins import network
    from .formulas import probe
    from .styles import load

    probe()
    load("georg")
    print("MathJax и адаптер georg проверены.")

    network()
    ink.pen_model()
    ink.tracer()
    print("Веса проверены. Модель текста, трассировщик и модель соединений загружены.")
