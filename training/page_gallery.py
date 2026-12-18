"""Offline gallery for a completed page study. Report all reserved groups."""

import argparse
import base64
from html import escape
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from training.vector_ink import svg

TITLE = {
    "one": "1 страница",
    "balanced": "4 · равный объём",
    "prompt": "4 · все фразы",
    "memory": "Память букв",
    "lora": "LoRA",
    "context": "Трансформер",
}
HEAD = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Чернила · Сравнение по страницам</title>
<style>
*{box-sizing:border-box}body{max-width:1600px;margin:auto;padding:3vw;background:#f6f6f2;color:#1b303a;font:16px/1.45 system-ui}h1{font-size:clamp(22px,3vw,40px);margin:7px 0;letter-spacing:-.04em}
small{color:#24665c;font-weight:650;letter-spacing:.07em}nav{display:flex;flex-wrap:wrap;gap:6px;padding:8px 0 15px}
button{background:white;border:1px solid #d5dedb;color:inherit;font:inherit;cursor:pointer;padding:7px 14px;border-radius:20px}button[aria-pressed=true]{color:white;background:#194d4b}
table{width:100%;border-spacing:0;background:white;min-width:1070px}th,td{text-align:center;padding:11px 6px;border-bottom:1px solid #dae2df}td{width:13%}th:first-child{width:9%;font-size:14px}td:nth-child(2){width:17%;background:white}
tr:nth-child(even){background:#f3f6f5}thead th{background:#e2ebe8;font-size:13px;position:sticky;top:0}img,svg{display:block;width:100%;height:auto;max-height:68px;object-fit:contain}
section{overflow:auto;max-height:70vh;border-radius:10px}p{max-width:970px;color:#425962;margin:8px 0 15px}a{color:#156758}.error{box-shadow:inset 0 -3px #cc6147}
</style><small>HWR200 &nbsp; / &nbsp; РУССКИЙ ТЕКСТ &nbsp; / &nbsp; RTX 4080 SUPER</small>
<h1>Четыре страницы для настройки, пятая для сравнения</h1>
<p>Слева фрагмент контрольного скана с другим текстом. Под номером группы указано, сколько фрагментов вошло в сравнение при равном объёме и сколько было всего. В последних четырёх вариантах использованы все отобранные фразы. Оранжевая линия отмечает расхождение с распознавателем. Нажмите на сгенерированное слово, чтобы скачать SVG.</p><nav>"""
TAIL = """</table></section><p>Масштаб подогнан под ячейку. Каждая кривая показана с постоянной толщиной пера. Все варианты получены с одним начальным состоянием шума на слово. Предобучение Scrawler частично пересекается с HWR200. <a href="https://huggingface.co/datasets/AntiplagiatCompany/HWR200">Источник сканов</a> · <a href="https://github.com/Levos06/Scrawler-open">Генератор</a></p>
<script>function show(i){document.querySelectorAll('tbody').forEach((el,k)=>el.hidden=k!==i);document.querySelectorAll('button').forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));document.querySelector('section').scrollTop=0}show(0)</script></html>"""


def gallery(log, scans, predictions, dest):
    with log.open() as f:
        rows = list(map(json.loads, f))
    refs = {r["reference"]: r for r in rows if "reference" in r}
    pred = {(r["group"], r["method"]): r["values"] for r in rows if "group" in r}
    if len({r["seed"] for r in rows if "seed" in r}) != 1:
        raise ValueError("Gallery requires a single seed")
    words = [v["word"] for v in next(iter(pred.values()))]
    doc = [HEAD]
    for j, w in enumerate(words):
        doc.append(f'<button onclick="show({j})">{escape(w)}</button>')
    doc.append(
        "</nav><section><table><thead><tr><th>Группа</th><th>Скан · другой текст</th>"
    )
    doc.extend(f"<th>{v}</th>" for v in TITLE.values())
    doc.append("</tr></thead>")
    with ZipFile(dest.with_suffix(".zip"), "w", ZIP_DEFLATED) as z:
        for j, w in enumerate(words):
            doc.append("<tbody hidden>")
            for g, r in refs.items():
                if not g.startswith("w") or not g[1:].isdigit():
                    raise ValueError("Bad sample id")
                a = r["assignments"]
                hold = {x.split("_")[0] for x in r["gallery"]}
                for key, count in [("one", 1), ("balanced", 4), ("prompt", 4)]:
                    pages = {x.split("_")[0] for x in a[key]}
                    if len(pages) != count or hold & pages or len(hold) != 1:
                        raise ValueError("Page overlap or wrong page count")
                if len(a["one"]) != len(a["balanced"]):
                    raise ValueError("Unmatched volumes")
                with np.load(scans / f"{g}.npz", allow_pickle=False) as data:
                    raw = data[r["gallery"][j % len(r["gallery"])]].tobytes()
                doc.append(
                    f"""<tr><th>{g[1:]}<br><small>{len(a["one"])} / {len(a["prompt"])}</small></th><td><img alt="Контрольный фрагмент" src="data:image/png;base64,{base64.b64encode(raw).decode()}"></td>"""
                )
                for k in TITLE:
                    v = pred[g, k][j]
                    if v["word"] != w:
                        raise ValueError("Different text")
                    name = f"{g}-{k}-{j}"
                    with np.load(
                        predictions / (name + ".npz"), allow_pickle=False
                    ) as data:
                        vector = svg(data["pred"], width=2.8)
                    z.writestr(name + ".svg", vector)
                    flag = "error" if v["cer"] else ""
                    doc.append(
                        f'<td class="{flag}"><a title="Скачать SVG" download="{name}.svg">{vector}</a></td>'
                    )
                doc.append("</tr>")
            doc.append("</tbody>")
    doc.append(
        TAIL.replace(
            "function show(i)",
            """document.querySelectorAll('a[download]').forEach(a=>a.href=URL.createObjectURL(new Blob([a.firstElementChild.outerHTML],{type:'image/svg+xml'})));function show(i)""",
        )
    )
    dest.write_text("".join(doc), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("log", "scans", "predictions", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    gallery(a.log, a.scans, a.predictions, a.dest)
