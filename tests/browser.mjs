import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { mkdtemp, rm, readFile } from "node:fs/promises";
import { once } from "node:events";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from "node:assert/strict";

const data = await mkdtemp(join(tmpdir(), "brs-"));
const server = spawn(
  process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python",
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
  await page.getByRole("textbox").fill("Тогда получим ответ");
  await page.getByLabel("Образец почерка").setInputFiles({name: "line.png", mimeType:"image/png", buffer:image});
  await button("По фрагменту").waitFor();
  await page.getByLabel("Вариантов на фразу").selectOption("6");
  await button("Оформить текст").click();
  await page.getByText(/отдельный образец/).waitFor({timeout:300000});
  const first=(await (await page.request.get(base+"/api/state")).json());
  assert.equal(first.samples.length,0);
  const own=await (await page.request.get(base+"/api/works/"+first.works[0].id)).json();
  assert.equal(own.solution, "Тогда получим ответ");
  assert.equal(own.report.engine,"stroke-v2");
  assert.equal(own.report.attempts,6);
  assert.equal(own.report.fragment,true);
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
  if ((await (await page.request.get(base+"/api/state")).json()).stroke) {
    await button("Штрихи из архива").waitFor();
  } else {
    await button("Мой почерк").nth(1).waitFor();
  }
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
