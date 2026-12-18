"""Public Russian tablet results, including unsuccessful words. Offline, no external scripts."""

import argparse
from html import escape
import json
from pathlib import Path
import numpy as np
from training.vector_ink import svg

HEAD = """<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Перо на планшете · 108 сравнений</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f5ee;color:#192f34;font:15px/1.45 system-ui,sans-serif}
main{max-width:1530px;margin:auto;padding:3vw}header{display:flex;justify-content:space-between;align-items:center}
strong{font-size:12px;letter-spacing:1.6px;color:#0d675a}a{color:#17665c}h1{font-size:clamp(24px,3.8vw,48px);letter-spacing:-.05em;line-height:1.1;margin:18px 0 12px}
p{max-width:970px;margin:9px 0;color:#43595a}nav{display:flex;gap:6px;flex-wrap:wrap;margin:20px 0 14px}
button{color:#183936;background:transparent;cursor:pointer;border:1px solid #c1ccc4;border-radius:20px;padding:8px 16px;font:inherit}
button[aria-pressed=true]{background:#15584e;color:white;border-color:#15584e}
section{overflow:auto;max-height:68vh;border:1px solid #dee5dc;border-radius:15px;background:white}
table{width:100%;min-width:880px;border-collapse:separate;border-spacing:0;table-layout:fixed}
th,td{text-align:center;border-bottom:1px solid #e3ebe5;padding:7px 6px}
th:first-child{width:54px}td{cursor:zoom-in;position:relative}td.miss:after{content:"";position:absolute;top:7px;right:7px;width:6px;height:6px;border-radius:50%;background:#c96c32}dialog{border:none;border-radius:18px;padding:24px;width:90vw}dialog svg{height:auto;max-height:70vh}dialog::backdrop{background:#11252acc}thead th{font-weight:550;position:sticky;top:0;background:#ddeae3;z-index:1}
td:nth-child(2){background:#eff6f0}tbody th{font-size:13px;font-weight:500;color:#788686}
svg{display:block;margin:auto;max-width:98%;height:var(--h);width:auto}
small{font-variant-numeric:tabular-nums}td:last-child{font-size:13px;font-variant-numeric:tabular-nums}footer{font-size:13px;margin:15px 0}
</style><main><header><strong>ПЛАНШЕТ &nbsp; / &nbsp; XP-PEN DECO 03</strong><small>12 групп · 9 слов</small></header>
<h1>Форма букв и соединения</h1>
<p>«Перо» — вторая запись на планшете. База видела другие слова этого автора. Два новых варианта дополнительно получили его алфавит из первой записи. Целое проверяемое слово им не показывали.</p>
<p>Мягкая обработка больше сохраняет форму отдельных букв. Усиленная даёт сети больше свободы. Точка отмечает расхождение с распознавателем, включая регистр. Нажмите на образец для увеличения.</p>
<dialog onclick="this.close()"><div></div><p>Нажмите, чтобы закрыть</p></dialog><nav>"""
END = """</table></section>
<footer>Все линии приведены к общей высоте внутри слова, пропорции сохранены. Разрывы реальных штрихов оценены по времени. Ни один вариант не отфильтрован по сходству с контрольной записью.<br>
Образцы — Д. Яценко и К. Смирнов, <a href="https://data.mendeley.com/datasets/3h6h5d7xg2/1">Russian Handwritings Tracked</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Траектории нормализованы и перерисованы в SVG.</footer>
<script>
document.querySelectorAll('td').forEach(t=>t.onclick=()=>{let d=document.querySelector('dialog');d.firstElementChild.replaceChildren(t.firstElementChild.cloneNode(true));d.showModal()})
function show(i){document.querySelectorAll('tbody').forEach((el,k)=>el.hidden=k!==i);
document.querySelectorAll('button').forEach((el,k)=>el.setAttribute('aria-pressed',String(k===i)));document.querySelector('section').scrollTop=0}show(0)
</script></main></html>"""


def render(root, report, out):
    data = json.loads(report.read_text())
    groups = data["per_group"]
    detail = "detail" in next(iter(groups.values()))
    names = sorted(groups, key=int)
    tabs = []
    bodies = []
    for i in [8, 0, 1, 2, 3, 4, 5, 6, 7]:
        rows = []
        widest = 1
        word = None
        for g in names:
            with np.load(root / f"{g}-{i}.npz", allow_pickle=False) as d:
                if word is None:
                    word = str(d["word"])
                if word != str(d["word"]):
                    raise ValueError("Mismatched word")
                row = f"<tr><th>{int(g):02}</th>"
                for method in (
                    "truth",
                    "base",
                    "light",
                    "detail" if detail else "strong",
                ):
                    q = d[method]
                    dx, dy = np.ptp(q[:, :2].cumsum(0), axis=0)
                    widest = max(widest, dx / dy)
                    miss = data["cases"][f"{g}-{i}.npz"]["errors"].get(method, 0) > 0
                    row += (
                        ('<td class="miss">' if miss else "<td>")
                        + svg(q, width=2.7)
                        + "</td>"
                    )
                rows.append(row + "</tr>")
        tabs.append(f'<button onclick="show({len(tabs)})">{escape(word)}</button>')
        height = min(59, 285 / widest)
        bodies.append(
            f'<tbody hidden style="--h:{height:.2f}px">' + "".join(rows) + "</tbody>"
        )
    header = "</nav><section><table><thead><tr><th>№</th><th>Перо</th><th>База</th><th>Мягкая обработка</th><th>Усиленная обработка</th></tr></thead>"
    intro = HEAD
    if detail:
        header = header.replace("Мягкая обработка", "После диффузии").replace(
            "Усиленная обработка", "С изломами пера"
        )
        intro = intro.replace(
            "Форма букв и соединения", "Изломы в движении пера"
        ).replace(
            "Мягкая обработка больше сохраняет форму отдельных букв. Усиленная даёт сети больше свободы.",
            "Справа восстановлены мелкие повороты по отдельным буквам этого автора. Случайного шума нет.",
        )
        if "combined" not in next(iter(groups.values())) or data.get("free_detail"):
            intro = intro.replace(
                "Изломы в движении пера", "Изломы пера без фильтра чтения"
            )
    out.write_text(
        intro + "".join(tabs) + header + "".join(bodies) + END, encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "report", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    render(a.root, a.report, a.out)
