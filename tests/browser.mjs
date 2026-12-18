import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { mkdtemp, rm, readFile } from "node:fs/promises";
import { once } from "node:events";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from "node:assert/strict";

const data = await mkdtemp(join(tmpdir(), "brs-"));
const server = spawn(
  process.platform === "win32"
    ? ".venv/Scripts/python.exe"
    : ".venv/bin/python",
  ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "0"],
  {
    env: { ...process.env, BRS_DATA_DIR: data },
  },
);
let browser;
try {
  let base;
  for await (const chunk of server.stderr.iterator({
    destroyOnReturn: false,
  })) {
    base = chunk.toString().match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
    if (base) break;
  }
  server.stderr.pipe(process.stderr);
  assert(base, "Server did not start");
  browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({
    viewport: { width: 1250, height: 735 },
  });
  page.setDefaultTimeout(60000);
  const button = (name) => page.getByRole("button", { name, exact: true });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(base);
  const image = await page
    .getByRole("img", { name: "Рукописная страница" })
    .screenshot();
  await button("Свой текст").click();
  // Private checkouts may select a bundled profile on launch.
  const currentStyle = page.locator("aside button.style").first();
  await currentStyle.click();
  await button("Создать профиль").click();
  const full = page.getByLabel("Полный профиль · от четырёх страниц");
  assert(await full.isChecked());
  await page.getByLabel("Имя профиля").fill("Листы");
  const sampleRoute = "**/api/writers/scan";
  await page.route(sampleRoute, async route => route.fulfill({
    json: [1, 1, 2, 3, 4].map((n, i) => ({
      page: n, page_id: String(n).repeat(64), label: "проверка" + "а".repeat(i),
      trace: [[0, 0, 0], [1, 1, 1]],
      image: image.toString("base64"),
    }))
  }));
  await page.locator('.writer-file input').setInputFiles({
    name:"sample.png",mimeType:"image/png",buffer:image
  });
  for (let i=1;i<=4;i++) await page.getByLabel("Подтвердить строку " + i).check();
  assert(await button("Создать профиль · выбрано 4").isDisabled());
  await page.getByLabel("Подтвердить строку 5").check();
  await page.getByText(/Страниц для настройки — 4/).waitFor();
  assert(await button("Создать профиль · выбрано 5").isEnabled());
  await page.unroute(sampleRoute);
  await button("Планшет").click();
  const quick = page.getByLabel("Быстрый профиль без дообучения");
  assert(!(await quick.isChecked()));
  await quick.check();
  await page.getByText(/Веса модели останутся прежними/).waitFor();
  await page.getByLabel("Сравнить два варианта без обучения").check();
  await page.getByText(/Проверьте наклон и соединения букв/).waitFor();
  assert(!(await quick.isChecked()));
  const pad = page.locator(".writer-pad");
  const rect = await pad.boundingBox();
  await page.mouse.move(rect.x + 12, rect.y + 12);
  await page.mouse.down();
  await page.mouse.move(rect.x + 42, rect.y + 53, { steps: 12 });
  await page.mouse.up();
  await button("Добавить строку").click();
  assert.equal(await page.getByLabel("Подпись 1").inputValue(), "мягкий свет");
  await page.getByText(/Для первой пробы нужно ещё записей/).waitFor();
  assert(await button("Создать профиль · выбрано 1").isDisabled());
  await button("Закрыть").click();
  await currentStyle.click();
  await button("georg-studio2").click();
  await button("georg-studio2").waitFor();
  await currentStyle.click();
  await button("georg-studio3").click();
  await button("georg-studio3").waitFor();
  await currentStyle.click();
  await button("georg-studio4").click();
  await button("georg-studio4").waitFor();
  await currentStyle.click();
  await button("georg-studio5").click();
  await button("georg-studio5").waitFor();
  await currentStyle.click();
  await button("georg").click();
  assert.equal(await page.getByLabel("Вариантов на фразу").inputValue(), "6");
  assert.equal(
    await button("Чёрная ручка").getAttribute("aria-pressed"),
    "true",
  );
  await button("georg").waitFor();
  await button("Чёрная ручка").click();
  await button("Синяя ручка").click();
  const large = "Строка для проверки длины.\n".repeat(240) + "Конец работы";
  await page.getByRole("textbox").fill(large);
  assert.equal(await page.getByRole("textbox").inputValue(), large);
  const ownText = "Тогда получим ответ\n---\nПроверим решение\n---\nВсё верно";
  await page.getByRole("textbox").fill(ownText);
  await page
    .getByLabel("Образец почерка")
    .setInputFiles({ name: "line.png", mimeType: "image/png", buffer: image });
  await button("По фрагменту").waitFor();
  assert.equal(
    await button("Синяя ручка").getAttribute("aria-pressed"),
    "true",
  );
  await page.getByLabel("Вариантов на фразу").selectOption("6");
  await page.getByLabel("Формат PDF").selectOption("a5");
  await button("Оформить текст").click();
  const proof = page.getByRole("link", { name: /Превью PDF · 2/ });
  await proof.waitFor({ timeout: 300000 });
  const proofUrl = await proof.getAttribute("href");
  assert(proofUrl.includes("preview=true") && proofUrl.includes("size=a5"));
  const preview = await page.request.get(base + proofUrl);
  assert(preview.ok());
  assert(proofUrl.includes("ink=blue"));
  assert.equal((await preview.body()).toString("ascii", 0, 5), "%PDF-");
  await page.getByText(/отдельный образец/).waitFor({ timeout: 300000 });
  const first = await (await page.request.get(base + "/api/state")).json();
  assert.equal(first.samples.length, 0);
  const own = await (
    await page.request.get(base + "/api/works/" + first.works[0].id)
  ).json();
  assert.equal(own.solution, ownText);
  assert.equal(own.pages.length, 3);
  assert.equal(own.report.size, "a5");
  assert.equal(own.report.ink, "blue");
  assert.deepEqual(
    (
      await (
        await page.request.get(base + "/api/works/" + own.id + "?preview=true")
      ).json()
    ).pages,
    own.pages.slice(0, 2),
  );
  await page.getByRole("link", { name: "Весь PDF · 3 стр." }).waitFor();
  assert.equal(own.report.engine, "stroke-v2");
  assert.equal(own.report.attempts, 6);
  assert.equal(own.report.fragment, true);
  assert.equal(own.report.proof_rows.length, 3);
  await button("Чёрная ручка").click();
  assert(
    (await page.locator("header a.download").getAttribute("href")).includes(
      "ink=black",
    ),
  );
  assert((await proof.getAttribute("href")).includes("ink=black"));
  const inks = (await (await page.request.get(base + "/api/state")).json())
    .inks;
  assert.equal(
    await page.locator(".sheet > svg > path").last().getAttribute("fill"),
    inks.black,
  );
  await page.getByRole("button", { name: /Сверить строки/ }).click();
  const review = page.getByRole("dialog");
  const only = review.getByRole("checkbox");
  if (await only.count()) await only.uncheck();
  await review.getByText("Проверим решение", { exact: true }).waitFor();
  assert.equal(
    await review.locator("article svg path").first().getAttribute("fill"),
    inks.black,
  );
  await review.getByRole("button", { name: "К тексту" }).nth(1).click();
  const area = page.getByRole("textbox");
  await page.waitForFunction(
    () => {
      const el = document.querySelector("textarea");
      return el && el.selectionEnd > el.selectionStart;
    },
    null,
    { timeout: 4000 },
  );
  assert.equal(
    await area.evaluate((el) =>
      el.value.slice(el.selectionStart, el.selectionEnd),
    ),
    "Проверим решение",
  );
  await page.reload();
  await button("Мой почерк").click();
  const profile = page.getByRole("dialog");
  await profile
    .locator("input")
    .setInputFiles({ name: "page.png", mimeType: "image/png", buffer: image });
  await profile.getByRole("textbox").fill("Найти корни");
  await button("Сохранить образец").click();
  await profile.getByRole("img").waitFor();
  await button("Закрыть").click();
  await page.reload();
  if ((await (await page.request.get(base + "/api/state")).json()).stroke) {
    await currentStyle.click();
    await page.getByRole("dialog").getByRole("button", { name: "Штрихи из архива" }).click();
    await button("Штрихи из архива").waitFor();
  } else {
    await button("Мой почерк").nth(1).waitFor();
  }
  assert.equal(
    await button("Чёрная ручка").getAttribute("aria-pressed"),
    "true",
  );
  await page.getByRole("textbox").fill("2x+10=0");
  await button("Решить и оформить").click();
  await page
    .getByText("Пример", { exact: true })
    .waitFor({ state: "hidden", timeout: 300000 });
  await button("Текст решения").click();
  assert((await page.getByRole("textbox").inputValue()).includes("x=-5"));
  await button("В линейку").click();
  await button("Фиолетовые").click();
  const download = page.waitForEvent("download");
  await page.getByText("Скачать PDF").click();
  const output = await readFile(await (await download).path());
  assert.equal(output.toString("ascii", 0, 5), "%PDF-");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.reload();
  await button("Мои работы").click();
  await page
    .getByRole("dialog")
    .getByText(/2x\+10=0/)
    .click();
  await page.getByRole("textbox", { name: "Текст решения" }).waitFor();
  assert((await page.getByRole("textbox").inputValue()).includes("x=-5"));
  const mobilePdf = page.getByRole("link", { name: /Скачать всю работу/ });
  await mobilePdf.waitFor();
  assert.equal(
    await mobilePdf.getAttribute("href"),
    await page.locator("header a.download").getAttribute("href"),
  );
  await button("На весь экран").click();
  await button("Увеличить").click();
  await button("Свернуть").click();
  assert.deepEqual(errors, []);
  console.log("Browser test passed");
} finally {
  await browser?.close();
  if (server.exitCode === null) {
    server.kill("SIGTERM");
    await once(server, "exit");
  }
  await rm(data, { recursive: true, force: true });
}
