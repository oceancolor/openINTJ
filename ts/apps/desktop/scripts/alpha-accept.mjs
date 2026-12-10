/**
 * Alpha acceptance against a real Electron window.
 *
 * Dev (built out/):
 *   node scripts/alpha-accept.mjs
 * Packaged install:
 *   $env:OPENINTJ_PKG_EXE="E:\...\OpenINTJ.exe"; node scripts/alpha-accept.mjs
 *
 * Covers installer-or-build launch, memory accumulate/search/approve,
 * video/3D settings + progress, and Tencent Docs open-external.
 */
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { _electron as electron } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const desktopRoot = resolve(here, "..");
const exe = process.env.OPENINTJ_PKG_EXE?.trim();
const evidenceRoot =
  process.env.OPENINTJ_ACCEPT_DIR?.trim() ||
  (exe ? "E:\\forINTJwork\\alpha-accept" : join(tmpdir(), "openintj-alpha-accept"));
const workspace = join(evidenceRoot, "workspace");
const dataDir = join(evidenceRoot, "data");
const userData = join(evidenceRoot, "user-data");
const evidenceDir = join(evidenceRoot, "evidence");
for (const dir of [workspace, dataDir, userData, evidenceDir]) {
  mkdirSync(dir, { recursive: true });
}

const report = {
  startedAt: new Date().toISOString(),
  target: exe ? "package" : "build",
  exe: exe ?? null,
  evidenceRoot,
  checks: {},
};

const env = {
  ...Object.fromEntries(Object.entries(process.env).filter(([, v]) => typeof v === "string")),
  OPENINTJ_WORKSPACE_DIR: workspace,
  OPENINTJ_DATA_DIR: dataDir,
  LLM_PROVIDER: "mock",
  OPENINTJ_LLM_PROVIDER: "mock",
  EMBEDDING_PROVIDER: "mock",
  EMBED_PROVIDER: "mock",
  OPENINTJ_EMBEDDING_PROVIDER: "mock",
  OPENINTJ_PRODUCT_BEHAVIOR: "0",
  OPENINTJ_MEMORY_WRITER: "fixture",
  OPENINTJ_PLAYWRIGHT: "1",
  ELECTRON_DISABLE_SECURITY_WARNINGS: "1",
};
delete env.OPENINTJ_DESKTOP_NO_PERSIST;

const mainJs = join(desktopRoot, "out", "main", "index.js");
const userDataArg = `--user-data-dir=${userData}`;
const devElectron = join(desktopRoot, "node_modules", "electron", "dist", "electron.exe");

const launchOpts = exe
  ? {
      executablePath: exe,
      args: [userDataArg],
      env,
      timeout: 120_000,
    }
  : {
      executablePath: devElectron,
      args: [userDataArg, mainJs],
      env,
      timeout: 120_000,
    };

const shot = async (page, name) => {
  await page.screenshot({ path: join(evidenceDir, name), fullPage: true }).catch(() => undefined);
};

const sendChat = async (page, text) => {
  const panel = page.getByTestId("chat-panel");
  const input = panel.locator("textarea").first();
  await input.fill(text);
  await panel.getByRole("button", { name: "发送" }).click();
};

/** 受控开关要等配置 IPC 回来才改 checked，Playwright 的 uncheck 会误判失败。 */
const setChecked = async (page, checkbox, want) => {
  const deadline = Date.now() + 15_000;
  while ((await checkbox.isChecked()) !== want) {
    if (Date.now() > deadline) {
      throw new Error(`checkbox did not become ${want ? "checked" : "unchecked"}`);
    }
    await checkbox.click();
    await page.waitForTimeout(400);
  }
};

const main = async () => {
  if (exe && !existsSync(exe)) throw new Error(`missing package: ${exe}`);
  if (!exe && !existsSync(mainJs)) throw new Error(`missing build: ${mainJs}`);

  const app = await electron.launch(launchOpts);
  app.process().stderr?.on("data", (chunk) => {
    const text = chunk.toString().trim();
    if (text) console.error(`[electron] ${text}`);
  });

  try {
    const page = await app.firstWindow({ timeout: 120_000 });
    await page.waitForLoadState("domcontentloaded");
    await page.waitForSelector('[data-testid="workspace-workbench"]', { timeout: 90_000 });
    const title = await page.title();
    report.title = title;
    report.checks.launch = /OpenINTJ/i.test(title);
    await shot(page, "01-launch.png");
    if (!report.checks.launch) throw new Error(`unexpected title: ${title}`);

    await page.getByLabel("对话模型").selectOption("mock");

    const memoryPhrase = "记住：Alpha验收芒果周五口令";
    await sendChat(page, memoryPhrase);
    await page.getByTestId("chat-panel").getByText("[mock] 收到", { exact: false }).waitFor({
      timeout: 60_000,
    });
    await page.getByRole("button", { name: /^记忆/ }).click();
    await page.getByRole("button", { name: "通过并写入" }).waitFor({ timeout: 30_000 });
    await shot(page, "02-memory-pending.png");
    const pendingText = await page.getByTestId("memory-panel").innerText();
    report.checks.memoryPending = pendingText.includes("芒果周五口令");

    await page.getByPlaceholder("检索记忆（留空=最近片段）").fill(memoryPhrase);
    await page.getByRole("button", { name: "检索" }).click();
    const hit = page.getByTestId("memory-panel").getByText(memoryPhrase, { exact: true });
    await hit.first().waitFor({ timeout: 20_000 });
    report.checks.memorySearch = (await hit.count()) >= 1;
    await shot(page, "03-memory-search.png");

    await page.getByRole("button", { name: "通过并写入" }).click();
    await page.getByText("已通过生效").waitFor({ timeout: 20_000 });
    await page.getByText("暂无待审候选").waitFor({ timeout: 20_000 });
    report.checks.memoryGovern = true;
    await shot(page, "04-memory-approved.png");

    await page.getByRole("button", { name: "设置", exact: true }).click();
    await page.getByTestId("media-settings").waitFor();
    const aspect = page.getByTestId("video-aspect-ratio");
    await aspect.selectOption("9:16");
    await page.getByText("已保存并立即生效").waitFor({ timeout: 20_000 });
    report.checks.videoAspect = (await aspect.inputValue()) === "9:16";
    const videoToggle = page.getByRole("checkbox", { name: /生视频/ });
    const meshToggle = page.getByRole("checkbox", { name: /生 3D/ });
    report.checks.mediaToggles = (await videoToggle.isChecked()) && (await meshToggle.isChecked());
    await setChecked(page, videoToggle, false);
    await page.waitForTimeout(1500);
    await sendChat(page, "生成一段关闭验收视频");
    await page.getByText("生视频已在设置中关闭").waitFor({ timeout: 30_000 });
    report.checks.videoDisabled = true;
    await shot(page, "05-video-disabled.png");

    await page.getByRole("button", { name: "设置", exact: true }).click();
    await setChecked(page, page.getByRole("checkbox", { name: /生视频/ }), true);
    await page.waitForTimeout(1500);
    await sendChat(page, "生成一段进度验收视频");
    await page.getByText("生视频（running）：polling").waitFor({ timeout: 20_000 });
    report.checks.videoProgress = true;
    await shot(page, "06-video-progress.png");
    await page.getByText("已生成视频并写入工作区").waitFor({ timeout: 30_000 });
    report.checks.videoCompleted = true;

    await sendChat(page, "生成一个三维验收模型");
    await page.getByText("生3D（running）：polling").waitFor({ timeout: 20_000 });
    report.checks.meshProgress = true;
    await page.getByText("已生成 3D 模型并写入工作区").waitFor({ timeout: 30_000 });
    report.checks.meshCompleted = true;
    await shot(page, "07-mesh-done.png");

    await page.getByRole("button", { name: "设置", exact: true }).click();
    await page.getByTestId("open-tencent-docs").click();
    await page.getByTestId("tencent-docs-opened").waitFor({ timeout: 20_000 });
    report.checks.docsOpen = (
      await page.getByTestId("tencent-docs-opened").innerText()
    ).includes("docs.qq.com");
    await shot(page, "08-docs-open.png");

    const failed = Object.entries(report.checks).filter(([, ok]) => ok !== true);
    report.ok = failed.length === 0;
    if (!report.ok) report.failed = failed.map(([name]) => name);
  } finally {
    report.endedAt = new Date().toISOString();
    writeFileSync(join(evidenceRoot, "alpha-accept-report.json"), JSON.stringify(report, null, 2));
    await app.close().catch(() => undefined);
  }

  console.log(JSON.stringify(report, null, 2));
  if (!report.ok) process.exit(1);
};

main().catch((error) => {
  report.ok = false;
  report.error = error instanceof Error ? error.stack ?? error.message : String(error);
  report.endedAt = new Date().toISOString();
  writeFileSync(join(evidenceRoot, "alpha-accept-report.json"), JSON.stringify(report, null, 2));
  console.error(report.error);
  process.exit(1);
});
