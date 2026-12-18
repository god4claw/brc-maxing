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
    paths[root / "models/georg.pt"] = (
        "68ffb21fe2ea57925bab65101ba8a0bea215c9afe47c7fc3adfae73e2ecf60b7"
    )
    paths[root / "models/georg-studio2.pt"] = (
        "dc068f7851cdca52582d9fa7d1bab5096a983daf208a3e4bb6cb8fafd85d7a65"
    )
    paths[root / "models/georg-gestures.json"] = (
        "ba70fd3020e152f7ce1cd1735188d4c9559ccb2030661f4c42dcd4aaaa3e086d"
    )
    for f, sha in paths.items():
        if not f.is_file():
            raise SystemExit(f"Не найден файл {f}. Проверьте установку проекта.")
        with f.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        if digest != sha:
            raise SystemExit(f"Проверьте установку файла {f}")
    from . import ink
    from .joins import network
    from .formulas import probe
    from .styles import load

    probe()
    load("georg")
    load("georg-studio2")
    load("georg-studio3")
    load("georg-studio4")
    load("georg-studio5")
    from .context_pen import _bank

    _bank()
    print("MathJax и профили georg, georg-studio2, georg-studio3, georg-studio4 и georg-studio5 проверены.")

    network()
    ink.pen_model()
    ink.tracer()
    print("Веса проверены. Модель текста, трассировщик и модель соединений загружены.")
