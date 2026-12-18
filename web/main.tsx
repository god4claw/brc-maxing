import { WriterStudio, type LocalWriter } from "./WriterStudio";
import {
  Stats,
  SampleRow,
  routes,
  type Summary,
  type PageRecord,
} from "./Archive";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CircleHelp,
  Download,
  FileText,
  History,
  ImagePlus,
  LoaderCircle,
  Maximize,
  Minimize,
  Minus,
  PenLine,
  Plus,
  Settings2,
  Signature,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import "@fontsource-variable/manrope";
import "@fontsource/caveat/cyrillic-500.css";
import "./style.css";

type NamedStyle = LocalWriter["id"] | "georg" | "matvey" | "matvey-word" | "matvey-flow" | "matvey-motion" | "matvey-pairs" | "matvey-studio" | "georg-studio" | "georg-studio2" | "matvey-studio2" | "matvey-studio3" | "georg-studio3" | "georg-studio4" | "matvey-studio4" | "georg-studio5" | "matvey-studio5";
type Sample = { id: string; task: string };
type Info = {
  device: "cpu" | "cuda" | "mps";
  stroke: boolean;
  styles?: NamedStyle[];
  writers?: LocalWriter[];
  vocabulary: number;
  demo: string;
  works: (Sample & { created: string })[];
  samples: PageRecord[];
  summary: Summary;
  ai: boolean;
  endpoint: string;
  model: string;
  inks: Record<string, string>;
};
type Work = Sample & {
  pages: number[][][][];
  solution: string;
  personal: boolean;
  warnings: number[];
  report?: {
    format?: string;
    pen_width?: number | null;
    size?: string;
    engine?: string;
    attempts?: number;
    joined?: number;
    retries?: number;
    segments?: number;
    scripted?: number;
    repaired?: number;
    proof_rows?: {
      line: number;
      lines?: number[];
      text?: string;
      carry?: string;
      page: number;
      start: number;
      end: number;
    }[];
    fragment?: boolean;
    style?: NamedStyle;
    references?: number;
    ink?: string;
    paper?: string;
    sampled?: number;
    synthesized?: number;
    matches: number;
    used: number;
    lines: number;
    method: string;
    context: boolean;
  };
};
type Modal =
  "proof" | "history" | "profile" | "settings" | "help" | "style" | "writer" | null;
type Mode = "task" | "solution";

async function request(
  path: string,
  body?: FormData | object,
  method = body ? "POST" : "GET",
) {
  const r = await fetch("/api/" + path, {
    method,
    body: body instanceof FormData ? body : JSON.stringify(body),
    headers: {
      "X-BRS": "1",
      ...(body && !(body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : {}),
    },
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : "Не удалось обработать запрос. Проверьте данные.",
    );
  return data;
}
async function track(id: string, progress: (v: string) => void) {
  while (true) {
    const job = await request("jobs/" + id);
    if (job.status === "done") return job.result;
    if (job.status === "error") throw Error(job.label);
    progress(job.label);
    await sleep(900);
  }
}
const sleep = (n: number) => new Promise((resolve) => setTimeout(resolve, n));
const papers = [
  ["grid", "В клетку"],
  ["lined", "В линейку"],
  ["plain", "Чистая"],
];
const colors: Record<string, string> = {
  blue: "Синяя ручка",
  black: "Чёрная ручка",
  purple: "Фиолетовые",
  green: "Зелёные",
};

function Dialog({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  return (
    <dialog
      ref={dialog}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === dialog.current) close();
      }}
    >
      <section>
        <div className="row">
          <h2>{title}</h2>
          <button aria-label="Закрыть" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </section>
    </dialog>
  );
}

function Proof({
  doc,
  edit,
  ink,
}: {
  doc: Work;
  ink: string;
  edit: (line: number) => void;
}) {
  const rows = doc.report?.proof_rows ?? [];
  const width = doc.report?.pen_width;
  const lines = doc.solution.trim().split(/\r?\n/);
  const [only, setOnly] = useState(doc.warnings.length > 0);
  return (
    <div className="proof-list">
      <p>
        Проверено текстовых фрагментов — {doc.report?.segments}. Повторных
        попыток — {doc.report?.retries}. После повторной записи прошли проверку
        — {doc.report?.repaired}. Сверьте начало и конец слов, отдельные штрихи,
        формулы и индексы.
      </p>
      {!!doc.report?.scripted && (
        <p>
          Профиль {doc.report.style} собрал по буквам {doc.report.scripted} из{" "}
          {doc.report.segments} фрагментов. Для них проверена форма штрихов.
          Читаемость оцените по строкам ниже.
        </p>
      )}
      {doc.warnings.length > 0 && (
        <label>
          <input
            type="checkbox"
            checked={only}
            onChange={(e) => setOnly(e.target.checked)}
          />{" "}
          Только строки для проверки ({doc.warnings.length})
        </label>
      )}
      {rows.map(({ line, lines: sources, text, carry, page, start, end }, i) => {
        const flag = (sources ?? [line]).find((n) => doc.warnings.includes(n));
        const last = sources?.at(-1);
        if (only && !flag) return null;
        const paths = doc.pages[page - 1].slice(start, end);
        let x = Infinity,
          y = Infinity,
          x2 = -Infinity,
          y2 = -Infinity;
        for (const points of paths)
          for (const [a, b] of points) {
            x = Math.min(x, a);
            y = Math.min(y, b);
            x2 = Math.max(x2, a);
            y2 = Math.max(y2, b);
          }
        return (
          <article key={i} className={flag ? "flagged" : ""}>
            <div className="row">
              <strong>
                Лист {page} ·{" "}
                {last && last !== line
                  ? `строки ${line}–${last}`
                  : `строка ${line}`}
                {flag ? " · проверьте" : ""}
              </strong>
              <button onClick={() => edit(flag ?? line)}>К тексту</button>
            </div>
            <p>{text ?? lines[line - 1]}</p>
            {carry && (
              <small>
                Знак {carry === "=" ? "=" : ["\\Leftrightarrow", "\\iff"].includes(carry) ? "⇔" : "⇒"} повторяется в начале следующей строки.
              </small>
            )}
            <div className="proof-scroll">
              <svg
                role="img"
                aria-label={"Запись строки " + line}
                viewBox={[x - 4, y - 4, x2 - x + 8, y2 - y + 8].join(" ")}
                style={{
                  width: Math.ceil((x2 - x + 8) * 1.75),
                  maxHeight: 150,
                }}
              >
                <path
                  fill={width ? "none" : ink}
                  stroke={width ? ink : "none"}
                  strokeWidth={width ?? undefined}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  d={paths
                    .map((p) => {
                      const end = p.length === 1 ? "l0 0" : "";
                      return "M" + p.join(" L") + (width ? end : "Z");
                    })
                    .join(" ")}
                />
              </svg>
            </div>
          </article>
        );
      })}
    </div>
  );
}

function Preview({
  doc,
  size,
  partial,
  pdfHref,
  paper,
  ink,
  busy,
  edit,
}: {
  doc: Work;
  size: string;
  partial: boolean;
  pdfHref: string;
  paper: string;
  ink: string;
  busy: string;
  edit: () => void;
}) {
  const [zoom, setZoom] = useState(100),
    [page, setPage] = useState(0),
    [full, setFull] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFull(false);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  useEffect(() => {
    stage.current?.scrollTo(0, 0);
  }, [page]);
  const contours = doc.report?.format === "outlines";
  const filled = contours && !doc.report?.pen_width;
  const ratio =
    size === "letter"
      ? 612 / 792
      : size === "a5"
        ? 148 / 210
        : size === "a4"
          ? 210 / 297
          : contours
            ? 612 / 792
            : 210 / 297;
  const path = (doc.pages[page] ?? doc.pages[0])
    .map(
      (stroke) => "M" + stroke.join(" L") + (stroke.length === 1 ? "l0 0" : ""),
    )
    .join(" ");
  return (
    <main className={full ? "full" : ""} id="preview">
      <div className="row bar">
        <div className="flex">
          <strong>Предпросмотр</strong>
          {doc.id === "demo" && <small>Пример</small>}
        </div>
        <div className="flex">
          <button
            className="edit"
            title="Открыть текст решения"
            disabled={!!busy}
            onClick={() => {
              setFull(false);
              edit();
            }}
          >
            <FileText />
            Текст решения
          </button>
          <div className="zoom flex">
            <button
              aria-label="Уменьшить"
              disabled={zoom <= 60}
              onClick={() => setZoom(zoom - 10)}
            >
              <Minus />
            </button>
            <button title="Сбросить масштаб" onClick={() => setZoom(100)}>
              {zoom}%
            </button>
            <button
              aria-label="Увеличить"
              disabled={zoom >= 220}
              onClick={() => setZoom(zoom + 10)}
            >
              <Plus />
            </button>
            <i />
            <button
              aria-label={full ? "Свернуть" : "На весь экран"}
              onClick={() => setFull(!full)}
            >
              {full ? <Minimize /> : <Maximize />}
            </button>
          </div>
        </div>
      </div>
      <div className="stage" ref={stage}>
        <div
          className="sheet"
          style={{
            width: "calc(var(--sheet) * " + zoom / 100 + ")",
            aspectRatio: String(ratio),
          }}
        >
          {!contours && (
            <div className="rings">
              {Array.from({ length: 26 }, (_, i) => (
                <i key={i} />
              ))}
            </div>
          )}
          <svg
            viewBox={contours ? "0 0 827 1070" : "0 0 1240 1754"}
            role="img"
            aria-label="Рукописная страница"
          >
            {contours && paper !== "plain" && (
              <g stroke="#aec0ca" strokeWidth="0.47">
                {Array.from({ length: 57 }, (_, i) => (
                  <path
                    key={i}
                    d={"M0 " + i * 19.15 * (paper === "grid" ? 1 : 2) + "H827"}
                  />
                ))}
                {paper === "grid" &&
                  Array.from({ length: 44 }, (_, i) => (
                    <path key={i} d={"M" + (i * 19.15 + 1) + " 0V1070"} />
                  ))}
              </g>
            )}
            {!contours && paper !== "plain" && (
              <>
                <defs>
                  <pattern
                    id="grid"
                    width="32"
                    height={paper === "grid" ? 32 : 48}
                    patternUnits="userSpaceOnUse"
                  >
                    <path
                      d={paper === "grid" ? "M0 32V0H32" : "M0 0H32"}
                      stroke="#bad4ed"
                      strokeWidth="2"
                      fill="none"
                    />
                  </pattern>
                </defs>
                <rect width="1240" height="1754" fill="url(#grid)" />
                <path d="M96 0V1754" stroke="#ef9aa2" strokeWidth="1.8" />
              </>
            )}
            <path
              d={path}
              fill={filled ? ink : "none"}
              stroke={filled ? "none" : ink}
              strokeWidth={doc.report?.pen_width ?? 3.05}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </div>
      </div>
      <div className="proof-bar">
        <div className="pages flex">
          <button
            aria-label="Назад"
            disabled={!page}
            onClick={() => setPage(page - 1)}
          >
            <ChevronLeft />
          </button>
          {page + 1} <span>из</span> {doc.pages.length}
          <button
            aria-label="Вперёд"
            disabled={page === doc.pages.length - 1}
            onClick={() => setPage(page + 1)}
          >
            <ChevronRight />
          </button>
        </div>
        {doc.id !== "demo" && (!busy || partial) && (
          <a className="proof-link" href={pdfHref + "&preview=true"} download>
            <Download /> Превью PDF · {Math.min(doc.pages.length, 2)} стр.
          </a>
        )}
      </div>
      {doc.id !== "demo" && !busy && (
        <a className="mobile-pdf proof-link" href={pdfHref} download>
          <Download /> Скачать всю работу · {doc.pages.length} стр.
        </a>
      )}
      {busy && partial && (
        <div role="status" className="building">
          <LoaderCircle className="spin" /> {busy}
        </div>
      )}
      {busy && !partial && (
        <div className="loading">
          <LoaderCircle className="spin" />
          {busy}
        </div>
      )}
    </main>
  );
}

function motionDefault(info?: Info): NamedStyle | undefined {
  return info?.stroke && info.styles?.includes("matvey-motion")
    ? "matvey-motion"
    : undefined;
}

function styleName(style: NamedStyle, info: Info) {
  return style.startsWith("writer-")
    ? info.writers?.find(w => w.id === style)?.name ?? "Удалённый профиль"
    : style;
}

function savedStyle(style: NamedStyle | undefined, info?: Info) {
  // Keep the deleted ID visible so reopening a work never selects the archive.
  if (style?.startsWith("writer-")) return style;
  // Retired local experiments can still occur in saved reports.
  if (!style || !info?.styles || info.styles.includes(style)) return style;
  return style.startsWith("matvey-") ? motionDefault(info) : undefined;
}

function App() {
  const [info, setInfo] = useState<Info>(),
    [doc, setDoc] = useState<Work>();
  const [task, setTask] = useState(""),
    [solution, setSolution] = useState(""),
    [mode, setMode] = useState<Mode>("task");
  const [size, setSize] = useState(
    ["a4", "a5", "letter", "auto"].includes(localStorage.pdfSize)
      ? localStorage.pdfSize
      : "a4",
  );
  const [partial, setPartial] = useState<Work>();
  const [paper, setPaper] = useState(localStorage.paper || "grid"),
    [ink, setInk] = useState(
      Object.hasOwn(colors, localStorage.ink) ? localStorage.ink : "blue",
    );
  const [attempts, setAttempts] = useState(2);
  const [stroke, setStroke] = useState(false);
  const [fragment, setFragment] = useState<File>();
  const [named, setNamed] = useState<NamedStyle | undefined>();
  const [single, setSingle] = useState(false);
  function resetReference() {
    setSingle(false);
    setNamed(undefined);
    setFragment(undefined);
    setStroke(false);
  }
  const [outlines, setOutlines] = useState(false);
  const [personal, setPersonal] = useState(false),
    [modal, open] = useState<Modal>(null);
  const [busy, setBusy] = useState(""),
    [error, setError] = useState(""),
    [pending, setPending] = useState("");
  const [archiveQuery, setArchiveQuery] = useState("");
  const [similar, setSimilar] = useState<Summary>();
  const [notice, setNotice] = useState("");
  const [read, setRead] = useState(false);
  const [sampleTask, setSampleTask] = useState(""),
    [files, setFiles] = useState<File[]>([]),
    [photo, setPhoto] = useState<File>();
  const [ai, setAi] = useState(false),
    [context, setContext] = useState(false);
  const upload = useRef<HTMLInputElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const text = mode === "task" ? task : solution;
  const setText = mode === "task" ? setTask : setSolution;
  async function refresh() {
    const data: Info = await request("state");
    setInfo(data);
    if (!data.summary.lines && !single && !named) setPersonal(false);
    if (!data.vocabulary) setOutlines(false);
    return data;
  }
  function chooseWriter(id: LocalWriter["id"]) {
    resetReference();
    setNamed(id);
    setStroke(true);
    setPersonal(true);
    setOutlines(false);
    setContext(false);
    setAttempts(2);
    change(null);
  }
  async function removeWriter(writer: LocalWriter) {
    if (!confirm("Удалить профиль «" + writer.name + "»? Готовые работы останутся в истории.")) return;
    try {
      await request("writers/" + writer.id, undefined, "DELETE");
      if (named === writer.id) {
        resetReference();
        setPersonal(false);
      }
      await refresh();
    } catch (e) { fail(e); }
  }
  function fail(e: unknown) {
    setError(e instanceof Error ? e.message : "Ошибка подключения");
  }
  function change(m: Modal) {
    if (m !== "profile") {
      setNotice("");
      setArchiveQuery("");
      setSimilar(undefined);
      setFiles([]);
      setSampleTask("");
    }
    setError("");
    open(m);
  }
  useEffect(() => {
    Promise.all([refresh(), request("works/demo")])
      .then(([data, d]) => {
        setTask(data.demo);
        setDoc(d);
        setSolution("");
        const preferred = motionDefault(data);
        setPersonal(!!preferred || !!data.summary.lines);
        setStroke(!!data.stroke && (!!preferred || !!data.summary.lines));
        setOutlines(false);
        setSingle(false);
        setNamed(preferred);
        if (preferred) setAttempts(6);
        setFragment(undefined);
        const id = new URLSearchParams(location.search).get("work");
        if (id && data.works.some((w: Sample) => w.id === id)) {
          request("works/" + id)
            .then((w: Work) => {
              setDoc(w);
              setSolution(w.solution);
              setMode("solution");
              setTask(w.task);
              setPersonal(
                !!w.personal &&
                  (!!data.samples.length ||
                    !!w.report?.fragment ||
                    !!w.report?.style),
              );
              setSingle(!!w.report?.fragment);
              setNamed(savedStyle(w.report?.style, data));
              setStroke(
                !!w.report?.engine?.startsWith("stroke-") && !!data.stroke,
              );
              setAttempts(w.report?.attempts ?? 2);
              setOutlines(
                !w.report?.engine &&
                  w.report?.format === "outlines" &&
                  !!data.vocabulary,
              );
              setSize(w.report?.size ?? "auto");
              if (w.report?.size || w.report?.format === "outlines") {
                setInk(w.report.ink ?? "black");
                setPaper(w.report.paper ?? "grid");
              }
            })
            .catch(fail);
        }
        if (data.samples.length) {
          setPaper(localStorage.paper || data.summary.paper);
          if (!Object.hasOwn(colors, localStorage.ink))
            setInk(data.summary.ink);
        }
      })
      .catch(fail);
  }, []);
  async function addSample() {
    if (!files.length) return;
    setPending("Восстанавливаю штрихи…");
    setError("");
    try {
      let count = 0,
        saved = 0,
        skipped = 0;
      const problems: string[] = [];
      for (const file of files) {
        const prefix = count + 1 + "/" + files.length + " · ";
        setPending(prefix + "Загрузка…");
        const body = new FormData();
        body.set("image", file);
        body.set("task", sampleTask);
        try {
          const { id } = await request("samples", body);
          const result = await track(id, (v) => setPending(prefix + v));
          saved += result.saved.length;
          skipped += result.skipped.length;
          problems.push(
            ...result.failed.map((v: string) => file.name + " · " + v),
          );
        } catch (e) {
          problems.push(file.name + " · " + (e as Error).message);
        }
        count++;
        setFiles(files.slice(count));
        const data = await refresh();
        setPersonal(!!data.summary.lines);
        setStroke(!!data.stroke && !!data.summary.lines);
        setOutlines(false);
        setSingle(false);
        setNamed(undefined);
        setFragment(undefined);
        if (data.samples.length) {
          setPaper(data.summary.paper);
          if (!Object.hasOwn(colors, localStorage.ink))
            setInk(data.summary.ink);
        }
      }
      setNotice(
        "Добавлено страниц — " + saved + ". Повторов — " + skipped + ".",
      );
      setSimilar(undefined);
      if (problems.length) setError(problems.join(" "));
      setSampleTask("");
    } catch (e) {
      fail(e);
    } finally {
      setPending("");
    }
  }
  async function analyze() {
    if (!info) return;
    const ids = info.samples
      .filter((p) => ["legacy", "local"].includes(p.origin))
      .map((p) => p.id);
    if (
      !confirm(
        "Отправить " +
          ids.length +
          " стр. с условиями для анализа на " +
          info.endpoint +
          "? Модель может взимать оплату за каждую страницу.",
      )
    )
      return;
    setPending("Начинаю разбор…");
    setError("");
    setSimilar(undefined);
    try {
      const { id } = await request("analyze", ids);
      await track(id, setPending);
      setNotice("Разбор сохранён. Проверьте методы и шаги на страницах.");
    } catch (e) {
      fail(e);
    } finally {
      setPending("");
      await refresh();
    }
  }
  async function matchTask() {
    const body = new FormData();
    body.set("task", task);
    try {
      setSimilar(await request("match", body));
    } catch (e) {
      fail(e);
    }
  }
  async function attach(f?: File) {
    if (!f) return;
    setError("");
    if (ai) {
      setPhoto(f);
      if (task === info?.demo) setTask("");
      return;
    }
    setBusy("Распознаю условие");
    try {
      const body = new FormData();
      body.set("image", f);
      setTask((await request("read", body)).text);
      setRead(true);
      input.current?.focus();
    } catch (e) {
      fail(e);
    } finally {
      setBusy("");
    }
  }
  async function generate() {
    if (named?.startsWith("writer-") && !info?.writers?.some(w=>w.id===named)) {
      setError("Профиль этой работы удалён. Перед генерацией выберите другой почерк.");
      return;
    }
    if (
      text.trim().length >
      (mode === "solution" && personal && stroke ? 12000 : 5000)
    ) {
      setError(
        mode === "solution" && personal && stroke
          ? "В решении больше 12 000 знаков. Разделите его по задачам."
          : "В этом режиме до 5 000 знаков. Для длинного решения выберите «Свой текст» и почерк по фото или штрихам из архива.",
      );
      return;
    }
    setError("");
    setPartial(undefined);
    setBusy("Готовлю задание");
    try {
      const body = new FormData();
      body.set("task", text);
      body.set("size", size);
      body.set("paper", paper);
      body.set("color", ink);
      body.set("mode", mode);
      body.set("personal", String(personal));
      body.set("outlines", String(personal && outlines));
      body.set("attempts", String(attempts));
      body.set("stroke", String(personal && stroke));
      if (named) body.set("style", named);
      if (single && fragment) body.set("fragment", fragment);
      body.set("ai", String(ai));
      body.set("context", String(!single && !named && context));
      if (photo && mode === "task") body.set("image", photo);
      const { id } = await request("jobs", body);
      let shown = 0;
      while (true) {
        const state = await request("jobs/" + id);
        if (state.status === "error") throw Error(state.label);
        if (state.status === "done") break;
        if (state.ready > shown) {
          const sample = await request("works/" + id + "?preview=true");
          setPartial(sample);
          if (!shown)
            document
              .getElementById("preview")
              ?.scrollIntoView({ behavior: "smooth" });
          shown = sample.pages.length;
        }
        setBusy(state.label);
        await sleep(1100);
      }
      const work = await request("works/" + id);
      setDoc(work);
      setSolution(work.solution);
      setRead(false);
      await refresh();
      document
        .getElementById("preview")
        ?.scrollIntoView({ behavior: "smooth" });
    } catch (e) {
      fail(e);
    } finally {
      setPartial(undefined);
      setBusy("");
    }
  }
  async function remove(table: string, id: string) {
    if (
      !confirm(
        table === "works"
          ? "Удалить работу из истории?"
          : "Удалить образец вместе с фото и условием?",
      )
    )
      return;
    try {
      await request(table + "/" + id, undefined, "DELETE");
      if (table === "works" && doc?.id === id)
        setDoc(await request("works/demo"));
      setSimilar(undefined);
      await refresh();
    } catch (e) {
      fail(e);
    }
  }
  async function restore(id: string) {
    try {
      const work = await request("works/" + id);
      setDoc(work);
      setRead(false);
      setTask(work.task);
      setSolution(work.solution);
      setPhoto(undefined);
      setMode("solution");
      setPersonal(
        !!work.personal &&
          (!!info?.samples.length ||
            !!work.report?.fragment ||
            !!work.report?.style),
      );
      setSingle(!!work.report?.fragment);
      setNamed(savedStyle(work.report?.style, info));
      setFragment(undefined);
      setStroke(!!work.report?.engine?.startsWith("stroke-") && !!info?.stroke);
      setAttempts(work.report?.attempts ?? 2);
      setOutlines(
        !work.report?.engine &&
          work.report?.format === "outlines" &&
          !!info?.vocabulary,
      );
      setSize(work.report?.size ?? "auto");
      if (work.report?.size || work.report?.format === "outlines") {
        setInk(work.report.ink ?? "black");
        setPaper(work.report.paper ?? "grid");
      }
      change(null);
    } catch (e) {
      fail(e);
    }
  }
  function showText() {
    setMode("solution");
    setSolution(doc!.solution);
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.scrollIntoView({ block: "nearest" });
    });
  }
  const message = error && (
    <div className="error" role="alert">
      {error}
      <button onClick={() => setError("")}>
        <X />
      </button>
    </div>
  );
  if (!info || !doc)
    return (
      <div className="startup">
        {message || <LoaderCircle className="spin" />}
      </div>
    );
  const displayed = partial ?? doc;
  const pdfHref =
    "/api/works/" +
    displayed.id +
    "/pdf?" +
    new URLSearchParams({ paper, ink, size });
  const hasPhoto = photo && mode === "task";
  const title = {
    proof: "Сверка с исходником",
    history: "Мои работы",
    profile: "Почерк и решения",
    settings: "Настройки решения",
    help: "Как это работает",
    style: "Выберите почерк",
    writer: "Новый почерк",
  };
  return (
    <>
      <header>
        <div className="logo">
          <img src="/pen.svg" width="37" height="37" alt="" />
          BRS Maxing
        </div>
        <nav>
          <button
            className="active"
            onClick={() => {
              change(null);
              window.scrollTo(0, 0);
            }}
          >
            <PenLine />
            Редактор
          </button>
          <button disabled={!!busy} onClick={() => change("history")}>
            <History />
            Мои работы
          </button>
          <button disabled={!!busy} onClick={() => change("profile")}>
            <Signature />
            Мой почерк
          </button>
        </nav>
        <div className="actions flex">
          <button
            title="Настройки решения"
            disabled={!!busy}
            onClick={() => change("settings")}
          >
            <Settings2 />
          </button>
          <a
            className="download"
            aria-disabled={!!busy}
            href={busy ? undefined : pdfHref}
            title={
              busy
                ? "Полный PDF будет доступен после генерации"
                : "Скачать все страницы"
            }
            download
          >
            <Download />
            {busy
              ? "Готовим PDF"
              : doc.pages.length > 2
                ? "Весь PDF · " + doc.pages.length + " стр."
                : "Скачать PDF"}
          </a>
        </div>
      </header>
      <div className="editor">
        <aside>
          <div className="settings-scroll">
            <div className="row">
              <h1>
                {mode === "solution" && doc.id !== "demo"
                  ? "Решение"
                  : "Новая работа"}
              </h1>
              <button title="Как это работает" onClick={() => change("help")}>
                <CircleHelp />
              </button>
            </div>
            <fieldset disabled={!!busy}>
              <div className="seg">
                <button
                  className={mode === "task" ? "selected" : ""}
                  onClick={() => {
                    setMode("task");
                    setError("");
                  }}
                >
                  <BookOpen />
                  Задание
                </button>
                <button
                  className={mode === "solution" ? "selected" : ""}
                  onClick={() => {
                    setMode("solution");
                    setError("");
                  }}
                >
                  <FileText />
                  Свой текст
                </button>
              </div>
              <div className="input">
                <textarea
                  aria-label={
                    mode === "task" ? "Условие задания" : "Текст решения"
                  }
                  ref={input}
                  value={text}
                  onChange={(e) => {
                    setText(e.target.value);
                    setRead(false);
                    setError("");
                  }}
                  placeholder={
                    mode === "task"
                      ? "Введите условие или добавьте фото…"
                      : "Введите свой текст. Формулы можно записать в $…$"
                  }
                />
                {hasPhoto && (
                  <button className="photo" onClick={() => setPhoto(undefined)}>
                    {photo.name.slice(0, 28)} <X />
                  </button>
                )}
                <div className="row">
                  {mode === "task" ? (
                    <button
                      className="attach"
                      onClick={() => upload.current?.click()}
                    >
                      <ImagePlus />
                      Добавить фото
                    </button>
                  ) : (
                    <span>
                      {personal && outlines ? "Текст и формулы" : "LaTeX в $…$"}
                    </span>
                  )}
                  <input
                    ref={upload}
                    hidden
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    onChange={(e) => {
                      attach(e.target.files?.[0]);
                      e.target.value = "";
                    }}
                  />
                  {text ? (
                    <button
                      className="clear"
                      title="Очистить"
                      onClick={() => {
                        setText("");
                        setRead(false);
                      }}
                    >
                      <Trash2 />
                    </button>
                  ) : (
                    <button
                      className="link"
                      onClick={() =>
                        setText(mode === "task" ? info.demo : doc.solution)
                      }
                    >
                      Пример
                    </button>
                  )}
                </div>
              </div>
              {read && mode === "task" && (
                <p>Проверьте текст с фото. Для квадрата используйте x^2.</p>
              )}
              {mode === "solution" && personal && outlines && (
                <p>
                  Формулы пишите как x_i^2. Строка из трёх дефисов начинает
                  новый лист.
                </p>
              )}
              <hr />
              <h3>Оформление</h3>
              <div className="palette" role="group" aria-label="Цвет ручки">
                <strong>Ручка</strong>
                {["black", "blue", "purple", "green"].map((id) => {
                  const primary = id === "black" || id === "blue";
                  return (
                    <button
                      key={id}
                      type="button"
                      className={primary ? "pen-choice" : "extra-ink"}
                      aria-label={colors[id]}
                      title={colors[id]}
                      aria-pressed={ink === id}
                      onClick={() => {
                        setInk(id);
                        localStorage.ink = id;
                      }}
                    >
                      <span style={{ background: info.inks[id] }}>
                        {ink === id && <Check />}
                      </span>
                      {primary && colors[id].split(" ")[0]}
                    </button>
                  );
                })}
              </div>
              <div className="row">
                <label>Почерк</label>
                <button className="link" onClick={() => change("profile")}>
                  <Plus />
                  {info.samples.length
                    ? "Архив · " + info.samples.length
                    : "Добавить свой"}
                </button>
              </div>
              <button className="style row" onClick={() => change("style")}>
                <div className="flex">
                  <Signature />
                  <span>
                    {named
                      ? styleName(named, info)
                      : single
                        ? "По фрагменту"
                        : personal && stroke
                          ? "Штрихи из архива"
                          : personal
                            ? outlines
                              ? "Из моих записей"
                              : "Мой почерк"
                            : "Классический"}
                  </span>
                </div>
                <ChevronDown />
              </button>
              {info.stroke && (
                <div className="pen-sample">
                  <label className="link">
                    <ImagePlus />
                    {fragment
                      ? fragment.name.slice(0, 27)
                      : "Взять почерк с фото"}
                    <input
                      hidden
                      aria-label="Образец почерка"
                      type="file"
                      accept="image/jpeg,image/png,image/webp"
                      onChange={(event) => {
                        const f = event.target.files?.[0];
                        event.target.value = "";
                        if (!f) return;
                        if (f.size > 16000000) {
                          setError("Образец до 16 МБ.");
                          return;
                        }
                        setFragment(f);
                        setNamed(undefined);
                        setSingle(true);
                        setPersonal(true);
                        setStroke(true);
                        setOutlines(false);
                        setContext(false);
                        setError("");
                      }}
                    />
                  </label>
                  {single && (
                    <button
                      className="clear"
                      title="Убрать образец"
                      onClick={() => {
                        resetReference();
                        setPersonal(false);
                      }}
                    >
                      <X />
                    </button>
                  )}
                </div>
              )}
              {single && (
                <p>
                  {fragment
                    ? "Только этот образец. В архив он не попадёт."
                    : "Загрузите строку из нескольких слов для новой генерации."}
                </p>
              )}
              {personal && stroke && (
                <div className="variants">
                  <label htmlFor="attempts">Вариантов на фразу</label>
                  <select
                    id="attempts"
                    value={attempts}
                    onChange={(e) => setAttempts(Number(e.target.value))}
                  >
                    <option value="2">2 · Быстрее</option>
                    <option value="4">4 · Обычный отбор</option>
                    <option value="6">6 · Тщательный отбор</option>
                  </select>
                </div>
              )}
              <div className="size-row row">
                <label htmlFor="sheet-size">Формат PDF</label>
                <select
                  id="sheet-size"
                  value={size}
                  onChange={(e) => {
                    setSize(e.target.value);
                    localStorage.pdfSize = e.target.value;
                  }}
                >
                  <option value="a4">A4 · 210 × 297 мм</option>
                  <option value="a5">A5 · 148 × 210 мм</option>
                  <option value="letter">Letter · 216 × 279 мм</option>
                  <option value="auto">Исходный</option>
                </select>
              </div>
              <label>Бумага</label>
              <div className="papers">
                {papers.map(([id, label]) => (
                  <button
                    key={id}
                    className={paper === id ? "chosen" : ""}
                    onClick={() => {
                      localStorage.paper = id;
                      setPaper(id);
                    }}
                  >
                    <i className={id} />
                    {label}
                  </button>
                ))}
              </div>
              {named && paper === "grid" && (
                <p>
                  {doc.report?.style === named && doc.report.paper !== "grid"
                    ? "Сейчас изменился только фон. Оформите текст заново для переноса слов по ширине листа."
                    : "Длинные строки переносятся по ширине листа. Разделяйте абзацы пустой строкой."}
                </p>
              )}
            </fieldset>
            {doc.report?.engine?.startsWith("stroke-") ? (
              <p className="used">
                Модель штрихов ·{" "}
                {doc.report.style ? styleName(doc.report.style, info) :
                  (doc.report.fragment ? "отдельный образец" : "архив")}{" "}
                · строк для образца {doc.report.references}
              </p>
            ) : doc.report?.format === "outlines" ? (
              <button className="used" onClick={() => change("profile")}>
                Из записей взято {doc.report.sampled} фрагм. · достроено знаков{" "}
                {doc.report.synthesized}
              </button>
            ) : doc.report?.used ? (
              <button className="used" onClick={() => change("profile")}>
                В работе использовано {doc.report.used} из {doc.report.lines}{" "}
                строк
                {doc.report.context
                  ? " · совпадений по теме " + doc.report.matches
                  : ""}
              </button>
            ) : null}
            {!modal && message}
            {doc.report?.proof_rows?.length ? (
              <button
                type="button"
                className={"verify " + (doc.warnings.length ? "warn" : "")}
                disabled={!!busy}
                onClick={() => change("proof")}
              >
                <BookOpen /> Сверить строки
                {doc.warnings.length
                  ? " · проверить " + doc.warnings.length
                  : ""}
              </button>
            ) : null}
            {doc.warnings.length > 0 && !doc.report?.proof_rows && (
              <p>Проверьте символы в строках {doc.warnings.join(", ")}.</p>
            )}
          </div>
          <div className="generate-actions">
            <button
              className="primary"
              disabled={
                !!busy || (single && !fragment) || (!text.trim() && !hasPhoto)
              }
              onClick={generate}
            >
              {busy ? (
                <>
                  <LoaderCircle className="spin" />
                  Создаю работу…
                </>
              ) : (
                <>
                  <Sparkles />
                  {mode === "task" ? "Решить и оформить" : "Оформить текст"}
                </>
              )}
            </button>
            <button
              disabled={!!busy}
              className="engine"
              onClick={() => change("settings")}
            >
              {mode === "solution"
                ? "Рукописный текст"
                : ai
                  ? info.model
                  : "Локально · уравнения с x"}
              {" · " +
                (info.device === "mps" ? "Metal" : info.device.toUpperCase())}
              <ChevronDown />
            </button>
          </div>
        </aside>
        <Preview
          key={displayed.id}
          doc={displayed}
          size={size}
          partial={!!partial}
          pdfHref={pdfHref}
          paper={paper}
          ink={info.inks[ink]}
          busy={busy}
          edit={showText}
        />
      </div>
      {modal && (
        <Dialog
          title={title[modal]}
          close={() => {
            if (!pending) change(null);
          }}
        >
          {modal === "proof" && (
            <Proof
              doc={doc}
              ink={info.inks[ink]}
              edit={(line) => {
                change(null);
                showText();
                requestAnimationFrame(() => {
                  const source = doc.solution.replace(/\r\n/g, "\n");
                  const offset = source.length - source.trimStart().length;
                  const a = source.trim().split("\n");
                  const start =
                    offset +
                    a.slice(0, line - 1).reduce((k, v) => k + v.length + 1, 0);
                  input.current?.setSelectionRange(
                    start,
                    start + a[line - 1].length,
                  );
                });
              }}
            />
          )}
          {modal === "profile" && (
            <>
              {info.samples.length > 0 ? (
                <>
                  <Stats summary={info.summary} />
                  {!!info.vocabulary && (
                    <p>
                      В словаре {info.vocabulary} слов и знаков. В режиме «Из
                      моих записей» они сохраняют форму штрихов. Остальные буквы
                      программа достраивает.
                    </p>
                  )}
                  {info.summary.habits?.slice(0, 2).map((h) => (
                    <p key={h}>{h}</p>
                  ))}
                  <div className="row archiveButtons">
                    <button
                      className="link"
                      disabled={!task || !!pending}
                      onClick={matchTask}
                    >
                      Подобрать к заданию
                    </button>
                    <button
                      className="link"
                      onClick={() => {
                        setPaper(info.summary.paper);
                        setInk(info.summary.ink);
                        localStorage.ink = info.summary.ink;
                      }}
                    >
                      Применить бумагу и цвет
                    </button>
                  </div>
                  {similar && (
                    <div className="matches">
                      <strong>Похожих страниц — {similar.matches}</strong>
                      {similar.method && (
                        <p>
                          {similar.provisional
                            ? "По черновому распознаванию"
                            : "Предпочтительный метод"}{" "}
                          — {routes[similar.method]}
                        </p>
                      )}
                      {similar.examples.map((o, i) => (
                        <p key={i}>
                          {o.related ? "Смежная тема · " : ""}
                          {o.filename} · стр. {o.page} ·{" "}
                          {o.example.method || "Похожее условие"}
                        </p>
                      ))}
                    </div>
                  )}
                </>
              ) : null}
              <p>
                Загрузите старую работу целиком. Подойдут PDF до 60 страниц или
                несколько фото. Для разных условий добавляйте работы по очереди.
              </p>
              <label className="drop">
                <Upload />
                {files.length
                  ? "Файлов — " + files.length
                  : "Выбрать PDF или фотографии"}
                <input
                  hidden
                  multiple
                  disabled={!!pending}
                  type="file"
                  accept="application/pdf,image/png,image/jpeg,image/webp"
                  onChange={(e) => {
                    setFiles(Array.from(e.target.files || []));
                    e.target.value = "";
                  }}
                />
              </label>
              <textarea
                className="old"
                value={sampleTask}
                maxLength={1500}
                onChange={(e) => setSampleTask(e.target.value)}
                placeholder="Условие к работе (необязательно)"
              />
              <button
                className="primary"
                disabled={!files.length || !!pending}
                onClick={addSample}
              >
                {pending ||
                  (files.length > 1
                    ? "Сохранить образцы"
                    : "Сохранить образец")}
              </button>
              {notice && <p className="notice">{notice}</p>}
              <p>
                Локально определяются штрихи, поля и интервалы. Названия методов
                в черновом распознавании могут быть ошибочными.
              </p>
              {info.samples.length > 0 && (
                <>
                  <h3>Ход решения</h3>
                  <p>
                    Для разбора всех шагов откройте страницу вручную или
                    вызовите в Codex <code>$brc-maxing</code> и попросите
                    разобрать архив. Изменения появятся после обновления.
                  </p>
                  {info.ai && (
                    <button
                      className="link"
                      disabled={
                        !!pending ||
                        info.summary.analyzed === info.samples.length
                      }
                      onClick={analyze}
                    >
                      Разобрать новые страницы через {info.model}
                    </button>
                  )}
                  {info.samples.length > 5 && (
                    <label className="archive-search">
                      Поиск по архиву
                      <input
                        type="search"
                        value={archiveQuery}
                        placeholder="Файл, номер задачи, тема или метод"
                        onChange={(event) =>
                          setArchiveQuery(event.target.value)
                        }
                      />
                    </label>
                  )}
                  {info.samples
                    .filter(
                      (p) =>
                        !archiveQuery.trim() ||
                        [
                          p.filename,
                          p.task,
                          p.notes.layout,
                          ...(p.notes.problems ?? []).flatMap((q) => [
                            q.problem,
                            q.topic,
                            q.method,
                            q.notation,
                          ]),
                        ]
                          .join(" ")
                          .toLowerCase()
                          .includes(archiveQuery.trim().toLowerCase()),
                    )
                    .map((p) => (
                      <SampleRow
                        key={p.id}
                        page={p}
                        locked={!!pending}
                        remove={() => remove("samples", p.id)}
                        save={async (id, notes) => {
                          try {
                            await request("samples/" + id + "/notes", notes);
                            setSimilar(undefined);
                            await refresh();
                            return true;
                          } catch (e) {
                            fail(e);
                            return false;
                          }
                        }}
                      />
                    ))}
                </>
              )}
            </>
          )}
          {modal === "history" && (
            <>
              {!info.works.length && (
                <p>
                  Здесь появятся созданные работы. Они сохраняются на этом
                  компьютере.
                </p>
              )}
              {info.works.map((s) => (
                <div className="item row" key={s.id}>
                  <button onClick={() => restore(s.id)}>
                    <FileText />
                    {s.task.slice(0, 64)}
                    <time>{new Date(s.created).toLocaleDateString("ru")}</time>
                  </button>
                  <button title="Удалить" onClick={() => remove("works", s.id)}>
                    <Trash2 />
                  </button>
                </div>
              ))}
            </>
          )}
          {modal === "writer" && (
            <WriterStudio request={request} track={track} saved={refresh} choose={chooseWriter} busy={pending} progress={setPending}/>
          )}
          {modal === "style" && (
            <>
              <p>Выберите образец для следующей генерации.</p>
              {info.stroke && (
                <>
                  <button className="style row writer-new" onClick={()=>change("writer")}>
                    <span>Создать профиль</span><Plus />
                  </button>
                  <p>По фото конспекта, PDF или штрихам с планшета</p>
                  {info.writers?.map(w => (
                    <div className="writer-choice" key={w.id}>
                      <button className="style row" onClick={()=>chooseWriter(w.id)}>
                        <span>{w.name}</span>{named === w.id ? <Check /> : <PenLine />}
                      </button>
                      <button aria-label={"Удалить профиль " + w.name} onClick={()=>removeWriter(w)}><Trash2/></button>
                      <p>{w.source === "tablet" ? "Планшет" : "Конспект"} · {w.fit} для настройки, {w.dev} для проверки · {w.selected === "lora" ? "с дообучением" : w.selected === "contrast" ? "влияние образцов ×1,5" : "по образцам"}</p>
                    </div>
                  ))}
                  {(info.styles ?? (["georg"] as const)).map((name) => (
                    <div key={name}>
                      <button
                        className="style row"
                        onClick={() => {
                          resetReference();
                          setNamed(name);
                          setStroke(true);
                          setPersonal(true);
                          setOutlines(false);
                          setContext(false);
                          setPaper(
                            localStorage.paper ||
                              (name !== "georg" ? "grid" : "plain"),
                          );
                          setInk("black");
                          setAttempts(6);
                          change(null);
                        }}
                      >
                        <span>{name}</span>
                        {named === name ? <Check /> : <PenLine />}
                      </button>
                      <p>
                        {name === "georg-studio5"
                          ? "Георгий · буквы с учётом соседей, варианты П, я, x, y, d и рукописные корни."
                          : name === "matvey-studio5"
                          ? "Матвей · связки и окончания слов, корни с загибом, дробные черты и ритм строки."
                          : name === "georg-studio4"
                          ? "Георгий · меняются петли и стойки букв, форма скобок, знаки деления и интервалы на клетке."
                          : name === "matvey-studio4"
                          ? "Матвей · плавные изменения внутри связок, варианты цифр и математических знаков."
                          : name === "georg-studio3"
                          ? "Георгий · тетрадная строка, степени, индексы и пределы интегралов. Выбери клетку для настройки строки."
                          : name === "matvey-studio3"
                          ? "Матвей · плавная линия текста на клетке, степени и индексы с учётом соседних знаков."
                          : name === "georg-studio2"
                          ? "Георгий · тетрадная нумерация, варианты букв и математических знаков. Для настройки слов выбери клетку."
                          : name === "matvey-studio2"
                          ? "Матвей · плавная коррекция штрихов и вариативные знаки. На клетке сохраняется толщина пера."
                          : name === "georg-studio"
                          ? "Георгий · тетрадные интервалы и варианты интегралов. Для настройки слов выбери клетку."
                          : name === "matvey-studio"
                          ? "Матвей · Motion с поправкой на состав слова и место в строке. Для настройки слов выбери клетку."
                          : name === "matvey-pairs"
                          ? "Матвей · пробная версия. Для знакомых слов сравнивает обычный Motion с вариантами из двух разных написаний."
                          : name === "matvey-motion"
                          ? "Матвей · подбирает связки по твоим записям. Сравнивает повторяющиеся слова на всех страницах и сохраняет толщину пера."
                          : name === "matvey-flow"
                          ? "Матвей · связное письмо. Использует короткие штрихи из личных образцов."
                          : name === "matvey-word"
                          ? "Экспериментальный профиль Матвея. Связки и интервалы зависят от всего слова."
                          : name === "matvey"
                          ? "Личный профиль Матвея. Работает на этом компьютере без загрузки фотографий."
                          : "Русские буквы и цифры по образцам Георгия. Фото и архив не нужны."}
                      </p>
                    </div>
                  ))}
                  <button
                    className="style row"
                    onClick={() => {
                      if (!info.samples.length) return change("profile");
                      resetReference();
                      setStroke(true);
                      setPersonal(true);
                      setOutlines(false);
                      change(null);
                    }}
                  >
                    <span>Штрихи из архива</span>
                    {personal && stroke && !single && !named ? (
                      <Check />
                    ) : (
                      <Signature />
                    )}
                  </button>
                  <p>
                    Модель пишет связные фразы. Для отдельного почерка выберите
                    «Взять почерк с фото» в редакторе и добавьте одну или
                    несколько строк одного автора без формул. Для более точного
                    отбора выберите 6 вариантов на фразу.
                  </p>
                </>
              )}
              <button
                className="style row"
                onClick={() => {
                  resetReference();
                  setPersonal(false);
                  change(null);
                }}
              >
                <span>Классический</span>
                {!personal && <Check />}
              </button>
              <button
                className="style row"
                onClick={() => {
                  if (!info.samples.length) return change("profile");
                  resetReference();
                  setPersonal(true);
                  setOutlines(false);
                  change(null);
                }}
              >
                <span>Мой почерк</span>
                {personal && !outlines && !stroke ? (
                  <Check />
                ) : (
                  info.samples.length || <Plus />
                )}
              </button>
              {!!info.vocabulary && (
                <>
                  <button
                    className="style row"
                    onClick={() => {
                      resetReference();
                      setPersonal(true);
                      setOutlines(true);
                      setPaper("grid");
                      change(null);
                    }}
                  >
                    <span>Из моих записей</span>
                    {personal && outlines ? <Check /> : info.vocabulary}
                  </button>
                  <p>
                    Слова из личного словаря и достроенные буквы. Для индексов
                    используйте x_i^2, для новой страницы — три дефиса на
                    отдельной строке.
                  </p>
                </>
              )}
            </>
          )}
          {modal === "settings" && (
            <>
              <p>
                Генерация работает на{" "}
                {info.device === "mps"
                  ? "Apple Metal (MPS)"
                  : info.device.toUpperCase()}
                . Для смены устройства перезапустите приложение с параметром{" "}
                <code>--device cpu</code>, <code>cuda</code> или{" "}
                <code>mps</code>. На вкладке «Свой текст» решатель отключён.
              </p>
              <p>
                Локальный режим решает линейные и квадратные уравнения с целыми
                коэффициентами. На Mac можно распознать фото. Проверьте степени
                и знаки после распознавания.
              </p>
              <label className="option">
                <input
                  type="checkbox"
                  checked={ai}
                  disabled={!info.ai || !!busy}
                  onChange={(e) => {
                    setAi(e.target.checked);
                    setPhoto(undefined);
                  }}
                />
                Подключить {info.model}
              </label>
              {info.ai ? (
                <p>
                  Для других предметов условие и фото отправляются на{" "}
                  {info.endpoint} при нажатии «Решить и оформить».
                </p>
              ) : (
                <p>
                  Для других предметов добавьте AI_API_KEY в файл .env по
                  образцу .env.example и перезапустите сервер. Подойдёт модель с
                  поддержкой изображений.
                </p>
              )}
              <label className="option">
                <input
                  type="checkbox"
                  disabled={!ai || !personal || single || !!named || !!busy}
                  checked={context}
                  onChange={(e) => setContext(e.target.checked)}
                />
                Передавать модели профиль, разборы и до двух фото похожих
                решений с условиями
              </label>
              <button className="primary" onClick={() => change(null)}>
                Готово
              </button>
            </>
          )}
          {modal === "help" && (
            <>
              <p>
                Пока идёт запись по образцу, первые два готовых листа можно
                открыть и скачать как превью. В конце нажмите кнопку загрузки
                вверху, чтобы получить всю работу. Формат PDF, бумагу и чернила
                можно поменять без новой генерации.
              </p>
              <p>
                1. В «Мой почерк» добавьте прошлые работы или оставьте
                классический образец.
              </p>
              <p>
                2. Введите уравнение, например 2x + 3 = 7. Можно сразу оформить
                готовое решение на вкладке «Свой текст». Для дробей используйте
                запись {"$\\frac{1}{2}$"}.
              </p>
              <p>
                3. Запустите генерацию. Она занимает от нескольких секунд до
                нескольких минут. Для исправлений откройте «Текст решения» и
                повторите оформление.
              </p>
              <p>
                4. Сверьте буквы, знаки и вычисления. «Скачать PDF» сохраняет
                текущий предпросмотр.
              </p>
            </>
          )}
          {message}
        </Dialog>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
