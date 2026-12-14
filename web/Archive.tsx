import { useState } from "react";
import { ChevronDown, Plus, Trash2 } from "lucide-react";

type Problem = {
  topic?: string;
  problem?: string;
  method?: string;
  steps?: string[];
  notation?: string;
  detail?: string;
  confidence?: string;
  evidence?: string;
};
type Notes = {
  problems?: Problem[];
  layout?: string;
  heading?: string;
  answer?: string;
  underline?: boolean;
  answer_line?: boolean;
};
export type PageRecord = {
  id: string;
  filename: string;
  task: string;
  origin: string;
  page: number;
  metrics: { warning?: string; readings?: string[]; traces?: number };
  notes: Notes;
};
export type Summary = {
  habits?: string[];
  pages: number;
  lines: number;
  analyzed: number;
  methods: [string, number][];
  paper: string;
  ink: string;
  matches: number;
  method: string;
  provisional: boolean;
  examples: {
    related?: boolean;
    filename: string;
    page: number;
    example: Problem;
  }[];
  layout: { margin?: number; pitch?: number };
};
const origin: Record<string, string> = {
  local: "Распознаны строки",
  legacy: "Старый образец",
  model: "Разбор модели",
  manual: "Проверено вручную",
  codex: "Разбор Codex",
};
export const routes: Record<string, string> = {
  factor: "Разложение на множители",
  square: "Выделение полного квадрата",
  vieta: "Теорема Виета",
  discriminant: "Дискриминант",
};

export function Stats({ summary: s }: { summary: Summary }) {
  return (
    <section className="stats">
      <div className="row">
        <strong>Профиль автора</strong>
        <span>
          Ход решения · {s.analyzed} из {s.pages}
        </span>
      </div>
      <div className="row figures">
        <div>
          <b>{s.pages}</b> страниц
        </div>
        <div>
          <b>{s.lines}</b> строк почерка
        </div>
        <div>
          <b>
            {s.layout.pitch ? Math.round(s.layout.pitch * 0.1694) + " мм" : "—"}
          </b>{" "}
          шаг строк
        </div>
      </div>
      {s.methods.length > 0 && (
        <div className="methods">
          {s.methods.slice(0, 5).map(([v, n]) => (
            <span key={v}>
              {v} · {n}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}

export function SampleRow({
  page: p,
  save,
  remove,
  locked,
}: {
  page: PageRecord;
  save: (id: string, n: Notes) => Promise<boolean>;
  remove: () => void;
  locked: boolean;
}) {
  const [edit, setEdit] = useState(false),
    [notes, setNotes] = useState<Notes>(p.notes);
  const problems = notes.problems ?? [];
  const patch = (index: number, delta: Problem) =>
    setNotes({
      ...notes,
      problems: problems.map((o, i) => (i === index ? { ...o, ...delta } : o)),
    });
  return (
    <div className="record">
      <div className="row">
        <button
          className="recordtitle"
          onClick={() => setEdit(!edit)}
          aria-expanded={edit}
        >
          <span>
            {p.filename} · стр. {p.page}
          </span>
          <ChevronDown />
        </button>
        <button disabled={locked} title="Удалить" onClick={remove}>
          <Trash2 />
        </button>
      </div>
      <div className="caption">
        {origin[p.origin]} · строк почерка — {p.metrics.traces ?? 1}
      </div>
      {p.metrics.warning && (
        <p>Сохранено для разбора метода. {p.metrics.warning}</p>
      )}
      <img src={"/api/samples/" + p.id} loading="lazy" alt="Строка почерка" />
      {p.task && <p>{p.task.slice(0, 120)}</p>}
      {p.notes.problems?.map((q, i) => (
        <div className="caption" key={i}>
          {[q.topic, q.method].filter(Boolean).join(" · ")}
        </div>
      ))}
      {!edit ? (
        <button className="link" onClick={() => setEdit(true)}>
          Открыть страницу и разбор
        </button>
      ) : (
        <>
          <a
            href={"/api/samples/" + p.id + "/page"}
            target="_blank"
            rel="noreferrer"
          >
            <img src={"/api/samples/" + p.id + "/page"} alt="Исходная работа" />
          </a>
          {p.metrics.readings && (
            <details>
              <summary>Черновое распознавание</summary>
              <p>{p.metrics.readings.join("\n")}</p>
            </details>
          )}
          {problems.map((q, i) => (
            <div key={i} className="problem">
              <div className="row">
                <strong>Задача {i + 1}</strong>
                <button
                  title="Убрать задачу из разбора"
                  onClick={() =>
                    setNotes({
                      ...notes,
                      problems: problems.filter((_, k) => k !== i),
                    })
                  }
                >
                  <Trash2 />
                </button>
              </div>
              {Object.entries({
                topic: "Тема",
                problem: "Условие",
                method: "Способ решения",
                notation: "Обозначения",
                evidence: "Подтверждающая запись на листе",
              }).map(([key, title]) => (
                <label key={key}>
                  {title}
                  <input
                    maxLength={1200}
                    value={String(q[key as keyof Problem] || "")}
                    onChange={(e) => patch(i, { [key]: e.target.value })}
                  />
                </label>
              ))}
              <label>
                Шаги решения, каждый с новой строки
                <textarea
                  value={q.steps?.join("\n") ?? ""}
                  onChange={(e) =>
                    patch(i, { steps: e.target.value.split("\n") })
                  }
                />
              </label>
              <label>
                Подробность
                <select
                  value={q.detail || "unknown"}
                  onChange={(e) => patch(i, { detail: e.target.value })}
                >
                  <option value="unknown">Не определена</option>
                  <option value="short">Кратко</option>
                  <option value="normal">Обычно</option>
                  <option value="full">С пояснениями</option>
                </select>
              </label>
              <label>
                Уверенность
                <select
                  value={q.confidence || "medium"}
                  onChange={(e) => patch(i, { confidence: e.target.value })}
                >
                  <option value="low">Низкая · исключить из подбора</option>
                  <option value="medium">Средняя</option>
                  <option value="high">Высокая</option>
                </select>
              </label>
            </div>
          ))}
          <button
            className="link"
            disabled={problems.length >= 20}
            onClick={() =>
              setNotes({
                ...notes,
                problems: [
                  ...problems,
                  { problem: !problems.length ? p.task.slice(0, 1200) : "" },
                ],
              })
            }
          >
            <Plus />
            Добавить задачу
          </button>
          <label>
            Оформление
            <textarea
              maxLength={700}
              value={notes.layout || ""}
              onChange={(e) => setNotes({ ...notes, layout: e.target.value })}
            />
          </label>
          <label>
            Заголовок
            <select
              value={notes.heading || "unknown"}
              onChange={(e) => setNotes({ ...notes, heading: e.target.value })}
            >
              <option value="unknown">Не определён</option>
              <option value="none">Без заголовка</option>
              <option value="short">ДЗ</option>
              <option value="homework">Домашняя работа</option>
            </select>
          </label>
          <label>
            Итог
            <select
              value={notes.answer || "unknown"}
              onChange={(e) => setNotes({ ...notes, answer: e.target.value })}
            >
              <option value="unknown">Не определён</option>
              <option value="label">Со словом «Ответ»</option>
              <option value="bare">Только результат</option>
            </select>
          </label>
          <button
            className="primary"
            disabled={locked}
            onClick={async () => {
              if (await save(p.id, notes)) setEdit(false);
            }}
          >
            Сохранить разбор
          </button>
        </>
      )}
    </div>
  );
}
