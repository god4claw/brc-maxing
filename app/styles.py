"""Named style prompts. No source images or ordered pen trajectories are needed."""

from pathlib import Path
import torch

from .transfer import Profile
from .rhythm import Rhythm

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"georg": ROOT / "models" / "georg.pt"}
SHAPES = {
    "semb": (1, 256),
    "embedding": (256,),
    "keys": (1, 32, 256),
    "target": (5,),
    "orientation": (16,),
    "delta": (1, 256),
    "spacing": (),
    "spread": (),
    "weight": (),
    "count": (),
}


def unpack(weights):
    result = {}
    if (
        weights.ndim != 2
        or weights.shape[1] != 4
        or not 1 <= len(weights) <= 4096
        or not torch.isfinite(weights).all()
    ):
        raise ValueError("Повреждены параметры штрихов.")
    for code, start, x, y in weights.tolist():
        if (
            not 32 <= code <= 0x10FFFF
            or int(code) != code
            or start not in (0, 1)
            or max(abs(x), abs(y)) > 8
        ):
            raise ValueError("Повреждены параметры символа.")
        strokes = result.setdefault(chr(int(code)), [])
        if start:
            strokes.append([])
        if not strokes:
            raise ValueError("Нет начала штриха.")
        strokes[-1].append((x, y))
    if any(len(stroke) < 2 for group in result.values() for stroke in group):
        raise ValueError("Слишком короткий штрих.")
    return result


class Style:
    def __init__(self, path, name):
        self.name = name
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.rhythm = Rhythm.unpack(state.pop("rhythm", None))
        flag = state.pop("notebook", torch.tensor(0))
        if flag.ndim != 0 or flag.item() not in (0, 1):
            raise ValueError("Повреждён режим соединения букв.")
        self.flow = bool(flag.item())
        self.curves = unpack(state.pop("math")) if "math" in state else {}
        script = state.pop("script", None)
        self.script = unpack(script) if script is not None else {}
        self.variation = {}
        if script is not None and "variation" in state:
            modes = state.pop("variation")
            if (
                modes.shape != script[:, 2:].shape
                or not torch.isfinite(modes).all()
                or modes.abs().max() > 0.11
            ):
                raise ValueError("Повреждены параметры вариаций букв.")
            self.variation = unpack(torch.cat([script[:, :2], modes], dim=1))
        self.observed = set()
        if self.script:
            codes = state.pop("observed", None)
            if (
                codes is None
                or codes.ndim != 1
                or not set(codes.tolist()) <= set(map(ord, self.script))
            ):
                raise ValueError("Повреждён список букв.")
            self.observed = {chr(int(c)) for c in codes}
        if set(state) != set(SHAPES) or any(
            tuple(state[k].shape) != shape or not torch.isfinite(state[k]).all()
            for k, shape in SHAPES.items()
        ):
            raise ValueError("Повреждён профиль почерка.")
        self.state = state
        self.weight = float(state["weight"])
        self.spacing = float(state["spacing"])
        self.count = int(state["count"])

    def __len__(self):
        return self.count

    def profile(self):
        p = Profile([])
        p.target = self.state["target"].numpy().astype(float)
        p.orientation = self.state["orientation"].numpy().astype(float)
        p.n = self.count
        return p

    @torch.no_grad()
    def condition(self, model):
        net = model.net
        device = net.src_emb.device

        def tensor(name):
            return self.state[name].to(device)

        semb = tensor("semb")
        return {
            "semb": semb,
            "embedding": tensor("embedding"),
            "style": net.semb_proj(semb) + net.src_emb[1:2] + tensor("delta"),
            "keys": torch.cat([net.enc.sink[None], tensor("keys")], 1),
            "spread": float(self.state["spread"]),
        }


def load(name):
    if name not in MODELS:
        raise ValueError("Неизвестный почерк.")
    return Style(MODELS[name], name)
