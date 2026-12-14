"""Evidence-based method retrieval and page geometry. Never infer a method from the question alone."""

from collections import Counter
import re
import math
from statistics import median

METHODS = {
    "vieta": "Теорема Виета",
    "factor": "Разложение на множители",
    "discriminant": "Дискриминант",
    "square": "Выделение полного квадрата",
}


def normalize(text):
    return (
        text.casefold()
        .replace("ё", "е")
        .replace("х", "x")
        .replace("²", "^2")
        .replace("**", "^")
        .replace("{", "")
        .replace("}", "")
    )


# Cross-topic examples transfer notation or a construction, not a proof.
RELATED = {
    "graph": {"gram": 1.2, "binary": 2.4},
    "binary": {"gram": 2.1, "mapping": 2.3, "basis": 2.8, "matrix": 1.4},
    "gram": {"matrix": 1.5, "basis": 1.4},
    "modular": {"gram": 2.7, "polynomial": 2.0, "basis": 1.7},
}


def family(text):
    s = normalize(text)
    if s.strip() in {
        "linear",
        "quadratic",
        "matrix",
        "derivative",
        "limit",
        "integral",
    }:
        return s.strip()
    if re.search(r"интеграл|∫|\\int\b", s):
        return "integral"
    if re.search(r"производн|дифференц", s):
        return "derivative"
    if re.search(r"\bпредел|\\?lim\b", s):
        return "limit"
    if re.search(r"лампоч|кнопк|двоичн\w* (?:пол|вектор|матриц)|над f[_ ]?[₂2]", s):
        return "binary"
    if re.search(r"\bграф(?:а|е|ом|ы|ов|у)?\b|раскраск|вершин\w* .*реб", s):
        return "graph"
    if re.search(r"по модулю|не сравнимо|над f[_ ]?[₃3]", s):
        return "modular"
    if re.search(
        r"(?:подмножеств|семейств|попарн).*(?:пересеч|∩)|матриц\w* грама|характеристическ\w* вектор",
        s,
    ):
        return "gram"
    if re.search(r"многочлен|одночлен", s):
        return "polynomial"
    if re.search(r"линейн\w* отображ|ядро и образ", s):
        return "mapping"
    if re.search(r"линейн\w* (?:не)?зависим|^базис$", s):
        return "basis"
    if re.search(r"матриц|определител|детерминант", s):
        return "matrix"
    if re.search(r"квадратн\w* уравн|дискриминант|виет|x\s*\^\s*2", s):
        return "quadratic"
    if re.search(r"линейн\w* уравн|x", s) and "=" in s:
        return "linear"
    return ""


def method(text):
    text = normalize(text)
    if "виет" in text:
        return "vieta"
    if "множител" in text or "факторизац" in text:
        return "factor"
    if "полн" in text and "квадрат" in text:
        return "square"
    if "дискримин" in text or re.search(r"\bd\s*=\s*b\^2", text):
        return "discriminant"
    return ""


def terms(text):
    return {
        t[:6]
        for t in re.findall("[a-zа-я]{3,}", normalize(text))
        if t[:4]
        not in {"реши", "дано", "зада", "найт", "опре", "рабо", "ответ", "урав"}
    }


def observations(page):
    notes = page["notes"]
    if page["origin"] in {"model", "codex", "manual"}:
        return [p for p in notes.get("problems", []) if p.get("confidence") != "low"]
    # OCR is only a provisional hint for a few robust method names.
    reading = " ".join(page["metrics"].get("readings", []))
    hint = method(reading)
    return [
        dict(
            problem=page["task"],
            topic=family(page["task"]) or family(reading),
            method=METHODS.get(hint, ""),
            evidence=reading,
            confidence="ocr",
        )
    ]


def rank(pages, task):
    """Match individual problems. Give each physical page at most one vote."""
    rows = []
    for page in pages:
        for obs in observations(page):
            text = " ".join(
                [obs.get(k, "") for k in ("topic", "problem", "method", "notation")]
            )
            if not obs.get("problem"):
                text += " " + page["task"]
            rows.append(
                (page, obs, terms(text), family(obs.get("topic", "")) or family(text))
            )
    df = Counter(t for _, _, words, _ in rows for t in words)
    cat = family(task)
    query = terms(task)
    found = {}
    for page, obs, words, kind in rows:
        related = RELATED.get(cat, {}).get(kind, 0)
        if cat and kind and cat != kind and not related:
            continue
        common = query & words
        if (
            related
            and kind == "matrix"
            and "матриц" not in normalize(obs.get("topic", ""))
        ):
            continue
        if cat in RELATED and not kind:
            continue
        score = 5.0 if cat and kind == cat else related
        score += sum(
            1 + math.log((1 + len(rows)) / (1 + df[t])) for t in common
        ) / math.sqrt(max(1, len(query)))
        if not score:
            continue
        if obs.get("confidence") == "ocr":
            score *= 0.68
        if obs.get("confidence") == "high":
            score *= 1.1
        key = page["id"]
        if score > found.get(key, {}).get("score", 0):
            found[key] = dict(
                id=key,
                page=page["page"],
                filename=page["filename"],
                score=round(score, 3),
                example=obs,
                related=bool(related),
            )
    return sorted(found.values(), key=lambda x: -x["score"])


def majority(values, default=None):
    counts = Counter(v for v in values if v not in (None, "unknown", ""))
    if not counts:
        return default
    best, n = counts.most_common(1)[0]
    return best if 2 * n > sum(counts.values()) else default


def build(pages, task=""):
    ranked = rank(pages, task)
    matches = {r["id"] for r in ranked}
    # Avoid transferring a layout learned from a single unusually sparse page.
    focus = [p for p in pages if p["id"] in matches]
    # Style evidence comes from the nearest comparable homework, not unrelated notes.
    direct = [r for r in ranked if not r["related"]]
    closest = (direct or ranked)[:2]
    selected = [
        p
        for r in closest
        for p in focus
        if p["id"] == r["id"] and p["notes"].get("layout")
    ]
    if len(focus) < 3:
        focus = pages
    writing = selected or focus
    layout = {}
    for attr in ("margin", "pitch", "height", "top", "indent", "right"):
        values = [p["metrics"][attr] for p in focus if attr in p["metrics"]]
        if values:
            layout[attr] = int(median(values))
    for key in ("underline", "answer_line", "centered"):
        value = majority([p["notes"].get(key, p["metrics"].get(key)) for p in focus])
        if value is not None:
            layout[key] = value
    # Confirmed observations outrank weak guesses from fragmentary OCR.
    confirmed = [
        r
        for r in ranked
        if r["example"].get("confidence") != "ocr"
        and method(r["example"].get("method", ""))
    ]
    votes = Counter()
    for r in confirmed or ranked:
        v = method(r["example"].get("method", ""))
        if v:
            votes[v] += 1
    winner = majority(list(votes.elements()))
    # Require repeated evidence for automatic selection, except for explicit task constraints.
    choice = method(task) or (winner if winner and votes[winner] >= 2 else "")
    if family(task) != "quadratic":
        choice = ""
    details = [r["example"].get("detail") for r in ranked]
    methods = Counter(
        o["method"] for p in pages for o in observations(p) if o.get("method")
    )
    return dict(
        pages=len(pages),
        lines=sum(p["metrics"].get("traces", 1) for p in pages),
        analyzed=sum(p["origin"] in {"manual", "model", "codex"} for p in pages),
        methods=methods.most_common(12),
        layout=layout,
        paper=majority([p["metrics"].get("paper") for p in focus], "grid"),
        ink=majority([p["metrics"].get("ink") for p in focus], "blue"),
        heading=majority([p["notes"].get("heading") for p in writing], "unknown"),
        answer=majority([p["notes"].get("answer") for p in writing], "unknown"),
        detail=majority(details, "unknown"),
        method=choice,
        votes=dict(votes),
        provisional=bool(votes and not confirmed),
        matches=len(ranked),
        examples=ranked[:4],
        habits=[
            v
            for v, _ in Counter(
                p["notes"]["layout"] for p in writing if p["notes"].get("layout")
            ).most_common(5)
        ],
    )
