"""Named style prompts. No source images or ordered pen trajectories are needed."""

from pathlib import Path
import torch
import numpy as np

from .transfer import Profile
from .numero import Numero
from .rhythm import ProofRhythm, Rhythm

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"georg": ROOT / "models" / "georg.pt"}
PERSONAL = ROOT / ".data" / "models" / "matvey.pt"
if PERSONAL.is_file():
    MODELS["matvey"] = PERSONAL
WORD_PROFILE = PERSONAL.with_name("matvey-word.pt")
if WORD_PROFILE.is_file():
    MODELS["matvey-word"] = WORD_PROFILE
FLOW_PROFILE = PERSONAL.with_name("matvey-flow.pt")
if FLOW_PROFILE.is_file():
    MODELS["matvey-flow"] = FLOW_PROFILE
MOTION_PROFILE = PERSONAL.with_name("matvey-motion.pt")
if MOTION_PROFILE.is_file():
    MODELS["matvey-motion"] = MOTION_PROFILE
PAIR_PROFILE = PERSONAL.with_name("matvey-pairs.pt")
if PAIR_PROFILE.is_file():
    MODELS["matvey-pairs"] = PAIR_PROFILE
for studio in ("matvey-studio", "georg-studio", "matvey-studio2", "georg-studio2"):
    path = (ROOT / "models" if studio == "georg-studio2" else PERSONAL.parent) / (studio + ".pt")
    if path.is_file():
        MODELS[studio] = path
        if studio.endswith("-studio2"):
            for version in ("3", "4", "5"):
                MODELS[studio[:-1] + version] = path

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


def math_samples(packs):
    if not isinstance(packs, list) or len(packs) > 16:
        raise ValueError("Повреждены варианты символов.")
    samples = {}
    for pack in packs:
        if not isinstance(pack, torch.Tensor) or not pack.is_floating_point():
            raise ValueError("Повреждены варианты символов.")
        for c, paths in unpack(pack).items():
            points = [p for line in paths for p in line]
            if (
                len(paths) > 6
                or len(points) > 512
                or any(
                    min(a) < 0 or max(a) > 1.001 or max(a) - min(a) < 0.01
                    for a in zip(*points)
                )
            ):
                raise ValueError("Повреждена форма математического символа.")
            samples.setdefault(c, []).append(paths)
    return samples


def function_samples(groups):
    """Whole handwritten operators, stored as pen-start, x, y triples."""
    if not isinstance(groups, dict) or groups.keys() - {"sin", "cos", "ln"}:
        raise ValueError("Повреждены названия функций.")
    result = {}
    for name, samples in groups.items():
        if not isinstance(samples, list) or not 2 <= len(samples) <= 16:
            raise ValueError("Повреждены варианты функций.")
        packs = []
        for sample in samples:
            if (
                not isinstance(sample, torch.Tensor)
                or not sample.is_floating_point()
                or sample.ndim != 2
                or sample.shape[1] != 3
                or not 2 <= len(sample) <= 512
            ):
                raise ValueError("Повреждены штрихи функции.")
            # Reuse the same pen boundary and coordinate checks as single symbols.
            tag = sample.new_full((len(sample), 1), ord(name[0]))
            packs.append(torch.cat((tag, sample), dim=1))
        result[name] = math_samples(packs)[name[0]]
    return result


def derivative_samples(packs):
    if not isinstance(packs, list) or len(packs) > 64:
        raise ValueError("Повреждены штрихи производных.")
    groups = {}
    for pack in packs:
        if (
            not isinstance(pack, torch.Tensor)
            or not pack.is_floating_point()
            or pack.ndim != 3
            or tuple(pack.shape[1:]) != (11, 2)
            or not 1 <= len(pack) <= 3
            or not torch.isfinite(pack).all()
            or pack.abs().max() > 1.5
            or (pack[:, -1, 1] - pack[:, 0, 1]).min() < 0.2
        ):
            raise ValueError("Повреждена форма штриха производной.")
        groups.setdefault(len(pack), []).append(pack.tolist())
    return groups


def math_table(value, size, maximum, ordered=False):
    if value is None:
        return ()
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or tuple(value.shape) != size
        or not torch.isfinite(value).all()
        or value.abs().max() > maximum
        or (ordered and (value.min() < 0 or (value.diff(dim=1) < 0).any()))
    ):
        raise ValueError("Повреждены параметры расположения формул.")
    return value.tolist()


class Style:
    def __init__(self, path, name):
        self.name = name
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.pen_lora = state.pop("pen_lora", None)
        if self.pen_lora is not None:
            from .adapters import factors

            factors(self.pen_lora)
            if set(state) != set(SHAPES) or any(
                not isinstance(v, torch.Tensor) or v.dtype != torch.float32
                or v.layout != torch.strided for v in state.values()
            ):
                raise ValueError("Неверный профиль адаптера.")
        width = state.pop("pen_width", None)
        if width is not None and (
            not isinstance(width, torch.Tensor)
            or width.ndim != 0
            or not width.is_floating_point()
            or not 0.5 <= width.item() <= 3.0
        ):
            raise ValueError("Повреждена толщина пера.")
        self.pen_width = float(width) if width is not None else None
        self.word_shear = 0.0
        from .pen_field import unpack as unpack_field

        self.pen_field = unpack_field(state.pop("pen_field", None))
        self.grid_context = None
        self.gap_context = None
        context = state.pop("grid_context", None)
        if self.pen_field is not None and context is None:
            raise ValueError("Для коррекции штрихов нужен контекст строки.")
        if context is not None:
            from .ink_context import SIZE

            self.grid_context = np.asarray(math_table(context, SIZE, 2))
            shear = math_table(state.pop("word_shear", None), (1, 1), 0.12)
            if shear:
                self.word_shear = shear[0][0]
            gap = math_table(state.pop("gap_context", None), (1, 2), 0.6)
            if not gap:
                raise ValueError("Нет профиля пробелов.")
            self.gap_context = np.asarray(gap)[0]
        self.rhythm = Rhythm.unpack(state.pop("rhythm", None))
        self.proof_rhythm = ProofRhythm.unpack(state.pop("proof_rhythm", None))
        if self.proof_rhythm and not self.rhythm:
            raise ValueError("Для профиля строк нужны параметры страницы.")
        flag = state.pop("notebook", torch.tensor(0))
        if flag.ndim != 0 or flag.item() not in (0, 1):
            raise ValueError("Повреждён режим соединения букв.")
        self.flow = bool(flag.item())
        self.curves = unpack(state.pop("math")) if "math" in state else {}
        self.math_variants = math_samples(state.pop("math_variants", []))
        self.math_functions = function_samples(state.pop("math_functions", {}))
        self.derivatives = derivative_samples(state.pop("derivative_marks", []))
        self.calculation_offsets = math_table(
            state.pop("calculation_offsets", None), (7, 6), 7
        )
        if self.calculation_offsets and not self.proof_rhythm:
            raise ValueError("Для отступов вычислений нужен профиль строк.")
        self.math_rules = math_table(state.pop("math_rules", None), (32, 17), 0.06)
        self.math_spacing = math_table(state.pop("math_spacing", None), (3, 5), 3, True)
        if (
            self.derivatives
            or self.math_variants
            or self.math_functions
            or self.math_rules
            or self.math_spacing
        ) and not self.curves:
            raise ValueError("Отсутствуют базовые формы символов.")
        script = state.pop("script", None)
        self.script = unpack(script) if script is not None else {}
        from .cursive import calibration, decode, contexts, StrokeOffsets

        self.calibration = calibration(state.pop("calibration", None))
        center = state.pop("center_number", torch.tensor(0))
        if center.ndim != 0 or center.item() not in (0, 1):
            raise ValueError("Повреждено положение номера задачи.")
        self.center_number = bool(center.item())
        self.numero = Numero.unpack(state.pop("numero", None))
        self.numero_alignment = Numero.unpack_alignment(
            state.pop("numero_alignment", None)
        )
        if self.numero_alignment is not None and self.numero is None:
            raise ValueError("Нет образцов для настройки номера задачи.")
        compact = state.pop("compact_limits", torch.tensor(0))
        if compact.ndim != 0 or compact.item() not in (0, 1):
            raise ValueError("Повреждены параметры формул.")
        self.compact_limits = bool(compact.item())

        self.forms = decode(self.script, state.pop("forms", {}))
        self.contexts = contexts(self.script, self.forms)
        offsets = state.pop("stroke_offsets", None)
        self.offsets = None
        if offsets is not None:
            if (
                not isinstance(offsets, torch.Tensor)
                or offsets.dtype != torch.float32
                or not self.forms
            ):
                raise ValueError("Повреждены поправки к траекториям.")
            self.offsets = StrokeOffsets(
                offsets.detach().numpy(),
                script.detach().numpy(),
                self.script,
                self.calibration,
            )
        word = state.pop("word_model", None)
        self.word_model = None
        if word is not None:
            from .word_model import WordAdapter

            self.word_model = WordAdapter(self, word)
        template = state.pop("body_script", None)
        if template is not None and (
            not isinstance(template, torch.Tensor) or template.dtype != torch.float32
        ):
            raise ValueError("Повреждены контуры букв.")
        self.body_script = unpack(template) if template is not None else None
        if self.body_script is not None and (
            self.word_model is None or self.body_script.keys() != self.script.keys()
        ):
            raise ValueError("Несовместимый набор контуров букв.")
        self.gestures = {}
        if "gestures" in state:
            from .letter_flow import unpack_gestures

            span = state.pop("max_run", 3)
            if (
                type(span) is not int
                or not 1 <= span <= 5
                or (span > 3 and "motion" not in state)
            ):
                raise ValueError("Неверная длина связки.")
            self.gestures = unpack_gestures(
                state.pop("gestures"), self.body_script, max_run=span
            )
        self.motion = None
        if "motion" in state:
            from .motion import Motion

            self.motion = Motion(state.pop("motion"), self.gestures)
        self.variation_fields = None
        self.repeat_thresholds = {}
        if "variation_fields" in state:
            from .hand_variation import Variations

            if self.motion is None:
                raise ValueError("Для повторов нужны параметры переходов.")
            self.variation_fields = Variations(state.pop("variation_fields"))
            if "repeat_thresholds" in state:
                values = state.pop("repeat_thresholds")
                if (
                    not isinstance(values, dict)
                    or "*" not in values
                    or len(values) > 4096
                    or any(
                        not isinstance(w, str)
                        or len(w) > 32
                        or (w != "*" and not w.isalpha())
                        or not isinstance(v, float)
                        or not 0.15 <= v <= 0.55
                        for w, v in values.items()
                    )
                ):
                    raise ValueError("Неверные параметры разброса повторных написаний.")
                self.repeat_thresholds = values
        self.ink_reader = None
        if "ink_reader" in state:
            from .ink_reader import InkReader

            if self.motion is None:
                raise ValueError("Для чтения нужны параметры переходов.")
            self.ink_reader = InkReader(state.pop("ink_reader"))
        self.word_pairs = None
        if "word_pairs" in state:
            from .word_pairs import WordPairs

            if self.ink_reader is None or self.motion.cadence is None:
                raise ValueError("Для пар нужны чтение и параметры наклона.")
            self.word_pairs = WordPairs(state.pop("word_pairs"), self.ink_reader)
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


def load_adapter(path):
    if not path.is_file() or path.stat().st_size > 512 * 1024:
        raise ValueError("Проверьте файл адаптера.")
    style = Style(path, "local-adapter")
    if style.pen_lora is None or not (
        3 <= style.count <= 64 and 0 < style.spacing <= 10
        and 0 < style.weight <= 3 and 0 < float(style.state["spread"]) <= 10
    ):
        raise ValueError("Нужен локальный адаптер из training.fit_lora.")
    return style
