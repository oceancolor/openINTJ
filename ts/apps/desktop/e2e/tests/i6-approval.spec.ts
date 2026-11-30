/**
 * I6 strict: real Electron + ApprovalBanner + grant + files on disk.
 *
 *   $env:OPENINTJ_PLAYWRIGHT="1"
 *   pnpm --filter @openintj/desktop run e2e:run -- e2e/tests/i6-approval.spec.ts
 */
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "../fixtures.js";

const artifactRoot =
  process.env["OPENINTJ_I6_DIR"]?.trim() || mkdtempSync(join(tmpdir(), "openintj-i6-"));
const evidenceDir = join(artifactRoot, "playwright-evidence");
const workspace = join(artifactRoot, "workspace");
const dataDir = join(artifactRoot, "data");

test.use({
  extraEnv: {
    OPENINTJ_WORKSPACE_DIR: workspace,
    OPENINTJ_DATA_DIR: dataDir,
    OPENINTJ_E2E_APPROVAL_SMOKE: "1",
    OPENINTJ_LLM_PROVIDER: "mock",
    LLM_PROVIDER: "mock",
    OPENINTJ_EMBEDDING_PROVIDER: "mock",
    EMBEDDING_PROVIDER: "mock",
    EMBED_PROVIDER: "mock",
    // Skip prelude LLM consumption; keep RFC-013 approval on.
    OPENINTJ_PRODUCT_BEHAVIOR: "0",
    OPENINTJ_CLASSIFIER: "0",
    OPENINTJ_DESKTOP_NO_PERSIST: "1",
  },
});

test.describe.configure({ mode: "serial", timeout: 180_000 });

test("I6: Desktop ApprovalBanner → grant → write files", async ({ page, electronApp }) => {
  test.skip(process.env["OPENINTJ_PLAYWRIGHT"] !== "1", "set OPENINTJ_PLAYWRIGHT=1");

  mkdirSync(evidenceDir, { recursive: true });
  mkdirSync(workspace, { recursive: true });
  mkdirSync(dataDir, { recursive: true });
  mkdirSync(join(workspace, "i6-strict"), { recursive: true });
  for (const name of ["grant-a.md", "grant-b.md"]) {
    const p = join(workspace, "i6-strict", name);
    if (existsSync(p)) unlinkSync(p);
  }

  const report: Record<string, unknown> = {
    startedAt: new Date().toISOString(),
    workspace,
    pid: electronApp.process().pid,
  };

  try {
    await page.waitForTimeout(1500);
    await page.screenshot({ path: join(evidenceDir, "01-launched.png"), fullPage: true });
    report.windowVisible = true;

    // Prefer mock profile in UI (scripted LLM still forced by env).
    const modelSelect = page.getByLabel("对话模型");
    if (await modelSelect.isVisible().catch(() => false)) {
      await modelSelect.selectOption("mock").catch(() => undefined);
    }

    const input = page.locator("textarea").first();
    await expect(input).toBeVisible({ timeout: 30_000 });
    await input.fill("请写入 i6-strict/grant-a.md 然后写入 i6-strict/grant-b.md");
    await page.getByRole("button", { name: "发送" }).click();
    await page.screenshot({ path: join(evidenceDir, "02-prompt-sent.png"), fullPage: true });

    const banner = page.getByTestId("approval-banner");
    await expect(banner).toBeVisible({ timeout: 90_000 });
    await expect(banner).toContainText(/需要审批/);
    await page.screenshot({ path: join(evidenceDir, "03-approval-banner.png"), fullPage: true });
    report.bannerSeen = true;

    await page.getByRole("button", { name: /批准并授权/ }).click();
    await page.screenshot({ path: join(evidenceDir, "04-after-grant-click.png"), fullPage: true });
    report.grantClicked = true;

    const grantA = join(workspace, "i6-strict", "grant-a.md");
    const grantB = join(workspace, "i6-strict", "grant-b.md");
    const deadline = Date.now() + 90_000;
    while (Date.now() < deadline) {
      if (existsSync(grantA) && existsSync(grantB)) break;
      await page.waitForTimeout(400);
    }
    await page.screenshot({ path: join(evidenceDir, "05-final.png"), fullPage: true });

    report.grantA = existsSync(grantA) ? readFileSync(grantA, "utf8") : null;
    report.grantB = existsSync(grantB) ? readFileSync(grantB, "utf8") : null;
    report.endedAt = new Date().toISOString();

    expect(existsSync(grantA), `missing ${grantA}`).toBe(true);
    expect(existsSync(grantB), `missing ${grantB}`).toBe(true);
    expect(readFileSync(grantA, "utf8")).toContain("I6-A");
    expect(readFileSync(grantB, "utf8")).toContain("I6-B");
  } finally {
    writeFileSync(join(evidenceDir, "report.json"), JSON.stringify(report, null, 2), "utf8");
  }
});
