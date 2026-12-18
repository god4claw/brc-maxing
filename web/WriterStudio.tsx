import { useRef, useState, type PointerEvent } from "react";
import { FileImage, PenLine, Trash2, Upload } from "lucide-react";

type Point = [number, number];
type Trace = [number, number, number][];
type Row = {
  label: string;
  checked: boolean;
  strokes?: Point[][];
  image?: string;
  trace?: Trace;
  width?: number;
  page?: number;
  page_id?: string;
  filename?: string;
};
export type LocalWriter = {
  id: `writer-${string}`;
  name: string;
  fit: number;
  dev: number;
  selected: "lora" | "prompt" | "contrast";
  source: "scan" | "tablet";
};
type Variant = "base" | "scan" | "lora" | "contrast";
type Result = LocalWriter & {
  samples: Partial<Record<Variant, Trace[]>>;
  recommended: Variant;
  base: Score;
  scan?: Score;
  lora?: Score;
  contrast?: Score;
};
type Score = { cer: number; errors: number[] };
type Props = {
  request: (path: string, data?: object) => Promise<any>;
  track: (id: string, progress: (s: string) => void) => Promise<Result>;
  saved: () => Promise<unknown>;
  choose: (id: LocalWriter["id"]) => void;
  busy: string;
  progress: (s: string) => void;
};
const prompts = [
  "мягкий свет",
  "весенний дождь",
  "тихое утро",
  "свежий хлеб",
  "облака",
  "летний день",
  "синие горы",
  "за окном",
  "этих примеров", "ещё раз", "число решений", "жёлтый лист",
  "функция растёт", "площадь фигуры", "объём шара", "точка пересечения",
  "выпишем ответ", "следующий шаг", "сумма ряда", "мягких теней",
  "найдём предел", "отсюда видно", "пусть дано", "таким образом",
  "раскроем скобки", "проверим условие", "по определению", "тогда получим",
  "для любого", "разность квадратов", "левая часть", "решение системы",
];

function checkCount(n: number) {
  return n >= 32 ? 6 : n >= 16 ? 4 : n >= 7 ? 2 : 1;
}

// Keep at least one example per page before taking the validation tail.
function byPage(rows: Row[]) {
  const groups = new Map<string, Row[]>();
  for (const row of rows) {
    const key = row.page_id ?? "";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(row);
  }
  const ordered: Row[] = [];
  for (let i = 0; ordered.length < rows.length; i++) {
    for (const group of groups.values()) if (group[i]) ordered.push(group[i]);
  }
  return ordered;
}

function Coverage({ rows }: { rows: Row[] }) {
  const n = rows.length;
  if (!n) return null;
  if (n > 64) return <p role="alert">Оставьте не больше 64 записей.</p>;
  if (n < 4) return <p>Для первой пробы нужно ещё записей — {4 - n}.</p>;
  const dev = checkCount(n);
  const words = (data: Row[]) =>
    data.flatMap(({ label }) => label.toLowerCase().match(/[а-яё]+/g) ?? []);
  const fit = words(rows.slice(0, -dev));
  const check = words(rows.slice(-dev));
  const seen = new Set(fit.join(""));
  const missing = [...new Set(check.join(""))].filter(c => !seen.has(c));
  const pairs = (ws: string[]) =>
    new Set(ws.flatMap(w => Array.from(w.slice(1), (_, i) => w.slice(i, i + 2))));
  const known = pairs(fit);
  const novel = [...pairs(check)].filter(x => !known.has(x));
  return (
    <div className="writer-coverage" role="status">
      <strong>Для профиля {n - dev} · для проверки {dev}</strong>
      <p>В образцах {seen.size} из 33 букв и {known.size} разных пар.</p>
      {missing.length > 0 && <p>В образцах для настройки пока нет букв «{missing.join(" ")}».</p>}
      {novel.length > 0 && <p>Новые пары в проверке — {novel.slice(0, 8).join(", ")}{novel.length > 8 ? "…" : ""}.</p>}
      <p>Проверочные записи отмечены в списке. Сверьте форму букв и соединения.</p>
    </div>
  );
}

function drawing(q: Trace) {
  let x = 0,
    y = 0;
  const paths: Point[][] = [[]];
  for (const [dx, dy, lift] of q) {
    paths.at(-1)!.push([(x += dx), (y += dy)]);
    if (lift) paths.push([]);
  }
  return paths.filter((s) => s.length);
}

function downloadSample(q: Trace, filename: string) {
  const paths = drawing(q);
  const pts = paths.flat();
  const xs = pts.map(([x]) => x);
  const ys = pts.map(([, y]) => y);
  const h = Math.max(0.01, Math.max(...ys) - Math.min(...ys));
  const pad = 0.1 * h;
  const box = [Math.min(...xs) - pad, Math.min(...ys) - pad,
    Math.max(...xs) - Math.min(...xs) + 2 * pad, h + 2 * pad];
  const body = paths.map(p =>
    '<polyline points="' + (p.length === 1 ? p.concat(p) : p).join(" ") + '"/>'
  ).join("");
  const content = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="' + box.join(" ") +
    '" fill="none" stroke="#1a2431" stroke-width="' + (h * 0.029) +
    '" stroke-linecap="round" stroke-linejoin="round">' + body + '</svg>';
  const url = URL.createObjectURL(new Blob([content], { type: "image/svg+xml" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function Ink({ paths }: { paths: Point[][] }) {
  const all = paths.flat();
  if (!all.length) return null;
  const xs = all.map((p) => p[0]),
    ys = all.map((p) => p[1]);
  const x = Math.min(...xs),
    y = Math.min(...ys);
  const height = Math.max(0.01, Math.max(...ys) - y),
    pad = height * 0.1;
  return (
    <svg
      className="ink-preview"
      viewBox={[
        x - pad,
        y - pad,
        Math.max(...xs) - x + pad * 2,
        height + pad * 2,
      ].join(" ")}
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth={height * 0.029}
    >
      {paths.map((s, i) => (
        <polyline key={i} points={s.concat(s.slice(-1)).join(" ")} />
      ))}
    </svg>
  );
}

function Original({ row }: { row: Row }) {
  return row.image ? (
    <img src={"data:image/jpeg;base64," + row.image} alt="Исходная строка" />
  ) : (
    <Ink paths={row.strokes!} />
  );
}

function Pad({ count, add }: { count: number; add: (r: Row) => void }) {
  const [lines, set] = useState<Point[][]>([]);
  const [label, setLabel] = useState(prompts[count] ?? "");
  const active = useRef<number | null>(null);
  function point(e: PointerEvent<SVGSVGElement>) {
    if (active.current !== e.pointerId) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const events = e.nativeEvent.getCoalescedEvents?.();
    const points = (events?.length ? events : [e.nativeEvent])
      .map(
        (p) =>
          [
            ((p.clientX - rect.left) * 800) / rect.width,
            ((p.clientY - rect.top) * 160) / rect.height,
          ] as Point,
      )
      .filter(([x, y]) => x >= 0 && y >= 0 && x <= 800 && y <= 160);
    set((prev) => [...prev.slice(0, -1), prev.at(-1)!.concat(points)]);
  }
  return (
    <>
      <p>
        Напишите фразу в поле ниже. Можно заменить её своей. Пишите как обычно,
        поднимая перо между штрихами.
      </p>
      <input
        type="text"
        aria-label="Фраза для записи"
        maxLength={44}
        value={label}
        onChange={(e) => setLabel(e.target.value)}
      />
      <svg
        className="writer-pad"
        aria-label="Поле для письма"
        viewBox="0 0 800 160"
        preserveAspectRatio="none"
        onPointerDown={(e) => {
          if (active.current !== null || e.button !== 0) return;
          active.current = e.pointerId;
          e.currentTarget.setPointerCapture(e.pointerId);
          set((prev) => [...prev, []]);
          point(e);
        }}
        onPointerMove={point}
        onPointerUp={(e) => {
          point(e);
          if (active.current === e.pointerId) active.current = null;
        }}
        onLostPointerCapture={(e) => {
          if (active.current === e.pointerId) active.current = null;
        }}
      >
        <path d="M0 114 H800" stroke="#bfd0fb" strokeWidth="1.5" />
        {lines.map((s, i) => (
          <polyline
            key={i}
            points={s.concat(s.slice(-1)).join(" ")}
            stroke="#172747"
            fill="none"
            strokeWidth="2.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}
      </svg>
      <div className="row">
        <button
          disabled={!lines.length}
          onClick={() => set(lines.slice(0, -1))}
        >
          Отменить штрих
        </button>
        <button
          className="link"
          disabled={!lines.some((s) => s.length > 2) || label.trim().length < 3}
          onClick={() => {
            add({
              label,
              strokes: lines.filter((s) => s.length),
              checked: true,
            });
            set([]);
            setLabel(prompts[count + 1] ?? "");
          }}
        >
          Добавить строку
        </button>
      </div>
    </>
  );
}

export function WriterStudio({
  request,
  track,
  saved,
  choose,
  busy,
  progress,
}: Props) {
  const [tablet, toggle] = useState(false);
  const [mode, setMode] = useState<"quick" | "compare" | "train">("train");
  const quick = mode === "quick";
  const [name, rename] = useState("");
  const [photos, setPhotos] = useState<Row[]>([]);
  const [pen, setPen] = useState<Row[]>([]);
  const [error, fail] = useState("");
  const [result, finish] = useState<Result>();
  const [pick, setPick] = useState<Variant>("base");
  const rows = tablet ? pen : photos,
    setRows = tablet ? setPen : setPhotos;
  const [fourPages, setFourPages] = useState(true);
  const expanded = !tablet && fourPages;
  const marked = rows.filter((r) => r.checked);
  const selected = expanded ? byPage(marked) : marked;
  const nFit = Math.max(0, selected.length - checkCount(selected.length));
  const pageCount = new Set(selected.slice(0, nFit).map(r => r.page_id).filter(Boolean)).size;
  async function perform(label: string, task: () => Promise<void>) {
    fail("");
    progress(label);
    try {
      await task();
    } catch (e) {
      fail(
        e instanceof Error
          ? e.message
          : "Не удалось завершить. Попробуйте ещё раз.",
      );
    } finally {
      progress("");
    }
  }
  function upload(files: File[], vector = false) {
    perform("Читаю образцы…", async () => {
      for (const [i, file] of files.entries()) {
        progress("Разбираю файл " + (i + 1) + " из " + files.length);
        const data = new FormData();
        data.append("image", file);
        if (vector) {
          const row: Row = await request("writers/vector", data);
          setPen(prev => [...prev, { ...row, filename: file.name, checked: false }]);
        } else {
          const batch: Row[] = await request("writers/scan", data);
          setPhotos(prev => [
            ...prev, ...batch.map(r => ({ ...r, filename: file.name, checked: false })),
          ]);
        }
      }
    });
  }
  function build() {
    perform("Подготавливаю строки…", async () => {
      const lines = selected.map(({ label, trace, strokes, width, page_id }) => ({
        page_id,
        label: label.trim(),
        trace,
        strokes,
        width,
      }));
      const { id } = await request("writers", {
        name: name.trim(), lines, four_pages: expanded, prompt_only: quick, compare_style: mode === "compare",
      });
      const profile = await track(id, progress);
      await saved();
      setPick(profile.recommended);
      finish(profile);
    });
  }
  const [probe, setProbe] = useState(0);
  if (result) {
    const reference = selected[selected.length - result.dev + probe];
    const titles = {
      base: tablet ? "Штрихи пера" : "По образцам",
      scan: "Профиль скана",
      lora: "С дообучением",
      contrast: "Влияние образцов ×1,5",
    };
    return (
      <div className="writer-studio">
        <p>
          Сравните, как написано «{reference.label}». Эта фраза не входила в
          обучение. {quick ? "Проверьте" : "Выберите"} вариант для профиля «{name.trim()}».
        </p>
        {result.dev > 1 && (
          <div className="seg">
            {selected.slice(-result.dev).map((_, i) => (
              <button
                key={i}
                className={probe === i ? "selected" : ""}
                aria-pressed={probe === i}
                onClick={() => setProbe(i)}
              >
                Фраза {i + 1}
              </button>
            ))}
          </div>
        )}
        <div className="writer-comparison">
          <b>Ваша запись</b>
          <Original row={reference} />
        </div>
        {(Object.keys(result.samples) as Variant[]).map((k) => (
          <label
            key={k}
            className={"writer-option" + (pick === k ? " picked" : "")}
          >
            <div className="flex">
              <input
                disabled={!!busy}
                type="radio"
                name="variant"
                value={k}
                checked={pick === k}
                onChange={() => setPick(k)}
              />
              <b>{titles[k]}</b>
              {!quick && k === result.recommended && <small>Автовыбор</small>}
            </div>
            <Ink paths={drawing(result.samples[k]![probe])} />
            {!!result[k]?.cer && (
              <small>
                {result[k]?.errors[probe]
                  ? "Распознавание нашло расхождение в этой фразе."
                  : "Есть расхождение в другой фразе."}
              </small>
            )}
          </label>
        ))}
        <button className="link" disabled={!!busy}
          onClick={() => downloadSample(result.samples[pick]![probe], `sample-${pick}-${probe + 1}.svg`)}>
          Скачать выбранную пробу в SVG
        </button>
        <p>
          Если закрыть окно, сохранится автоматический выбор. Перед большой
          работой проверьте ещё одну фразу.
        </p>
        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}
        <button
          disabled={!!busy}
          className="primary"
          onClick={() =>
            perform("Сохраняю…", async () => {
              await request("writers/" + result.id + "/choose/" + pick, {});
              await saved();
              choose(result.id);
            })
          }
        >
          {busy || "Писать этим почерком"}
        </button>
      </div>
    );
  }
  return (
    <div className="writer-studio">
      <p>
        Для полного профиля возьмите от четырёх страниц одного человека. Можно выбрать до 64 фраз.
        Для длинного текста добавьте разные фразы с нужными буквами и связками.
        Профиль останется на этом компьютере.
      </p>
      <fieldset disabled={!!busy}>
        <input
          type="text"
          aria-label="Имя профиля"
          placeholder="Имя профиля"
          maxLength={40}
          value={name}
          onChange={(e) => rename(e.target.value)}
        />
        <div className="seg">
          <button
            className={!tablet ? "selected" : ""}
            onClick={() => {
              toggle(false);
              fail("");
            }}
          >
            <FileImage />
            Фото или PDF
          </button>
          <button
            className={tablet ? "selected" : ""}
            onClick={() => {
              toggle(true);
              fail("");
            }}
          >
            <PenLine />
            Планшет
          </button>
        </div>
        {tablet ? (
          <>
            <Pad count={rows.length} add={(r) => setPen([...pen, r])} />
            <label className="writer-file">
              <Upload /> Добавить SVG со штрихами
              <input type="file" multiple accept=".svg,image/svg+xml" onChange={e => {
                const files = Array.from(e.target.files ?? []);
                e.target.value = "";
                if (files.length) upload(files, true);
              }} />
            </label>
            <p>Одна фраза в каждом SVG. Нужны осевые линии без заливки и трансформаций. Проверьте подписи и отметьте фразы.</p>
          </>
        ) : (
          <>
            <label className="writer-file">
              <Upload />
              Выбрать конспект
              <input
                type="file"
                multiple accept="image/jpeg,image/png,application/pdf"
                onChange={(e) => {
                  const files = Array.from(e.target.files ?? []);
                  e.target.value = "";
                  if (files.length) upload(files);
                }}
              />
            </label>
            <p>
              JPG, PNG или PDF до 16 МБ. Сверьте подписи, исправьте ошибки и
              отметьте только разборчивые русские фразы без формул и
              зачёркиваний.
            </p>
            <label className="flex">
              <input type="checkbox" checked={fourPages} onChange={e => setFourPages(e.target.checked)} />
              Полный профиль · от четырёх страниц
            </label>
            <p role="status">{expanded
              ? "Страниц для настройки — " + pageCount + ". Берём по одной фразе с каждого листа по очереди. Для быстрой пробы снимите галочку."
              : "Проба по фразам. Четырёх записей хватит для старта."}</p>
          </>
        )}
        <div className="writer-rows">
          {rows.map((r, i) => {
            const patch = (v: Partial<Row>) =>
              setRows(
                rows.map((item, k) => (k === i ? { ...item, ...v } : item)),
              );
            return (
              <div key={i}>
                <input
                  type="checkbox"
                  checked={r.checked}
                  aria-label={"Подтвердить строку " + (i + 1)}
                  onChange={(e) => patch({ checked: e.target.checked })}
                />
                <div>
                  {r.filename && <small style={{overflowWrap:"anywhere"}}>{r.filename}{r.page ? " · стр. " + r.page : ""}</small>}
                  {r.checked && selected.length >= 4 && <small> · {selected.indexOf(r) < nFit ? "настройка" : "проверка"}</small>}
                  <Original row={r} />
                  <input
                    aria-label={"Подпись " + (i + 1)}
                    type="text"
                    value={r.label}
                    maxLength={44}
                    onChange={(e) => patch({ label: e.target.value })}
                  />
                </div>
                <button
                  aria-label={"Убрать строку " + (i + 1)}
                  onClick={() => setRows(rows.filter((_, k) => k !== i))}
                >
                  <Trash2 />
                </button>
              </div>
            );
          })}
        </div>
        <Coverage rows={selected} />
        <fieldset className="writer-modes">
          <legend>Как настроить почерк</legend>
          <label className="flex">
            <input type="radio" name="writer-mode" checked={mode === "train"} onChange={() => setMode("train")} />
            Сравнить с дообучением LoRA
          </label>
          <label className="flex">
            <input type="radio" name="writer-mode" checked={mode === "compare"} onChange={() => setMode("compare")} />
            Сравнить два варианта без обучения
          </label>
          <label className="flex">
            <input type="radio" name="writer-mode" checked={quick} onChange={() => setMode("quick")} />
            Быстрый профиль без дообучения
          </label>
          <p>
            {quick
              ? "Покажем один вариант по образцам. Веса модели останутся прежними."
              : mode === "compare"
                ? "Во втором варианте влияние образцов увеличено в 1,5 раза. Проверьте наклон и соединения букв."
                : "Сравним письмо по образцам с дообученной версией. Вы сможете выбрать сами."}
          </p>
        </fieldset>
      </fieldset>
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
      <button
        className="primary"
        disabled={
          !!busy ||
          !name.trim() ||
          (expanded && pageCount < 4) ||
          selected.length < 4 ||
          selected.length > 64 ||
          selected.some(
            (r) => r.label.trim().length < 3 || r.label.trim().length > 44,
          )
        }
        onClick={build}
      >
        {busy || "Создать профиль · выбрано " + selected.length}
      </button>
      <p>
        Экспериментальный режим для некоммерческого использования. Исходные фото
        и движения пера в базе профилей не сохраняются.
      </p>
    </div>
  );
}
