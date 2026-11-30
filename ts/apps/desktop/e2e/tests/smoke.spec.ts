/**
 * Desktop E2E —— smoke 套件
 *
 * 覆盖默认装配（mock LLM + no-persist + 无 Dormant）下的关键路径。
 */
import { expect, test } from "../fixtures.js";

const chatInput = (page: import("@playwright/test").Page) =>
  page.getByTestId("chat-panel").locator("textarea").first();

test.describe("desktop smoke (mock provider, no persist)", () => {
  test("boots and renders workbench", async ({ page }) => {
    await expect(page).toHaveTitle(/OpenINTJ v0\.\d+\.\d+/);
    await expect(page.getByTestId("title-bar")).toBeVisible();
    await expect(page.getByTestId("title-bar-logo")).toBeVisible();
    await expect(page.getByTestId("title-bar")).not.toContainText("OpenINTJ");
    await expect(page.getByTestId("title-bar").getByRole("button", { name: "File" })).toBeVisible();
    await expect(page.getByTestId("workspace-workbench")).toBeVisible();
    await expect(page.getByLabel("对话模型")).toHaveValue("hunyuan-hy4");
    await expect(page.getByTestId("context-usage-ring")).toBeVisible();
  });

  test("keeps the workspace stage left of the agent rail", async ({ page }) => {
    const stage = page.getByTestId("workspace-workbench");
    const input = chatInput(page);
    const [stageBox, inputBox] = await Promise.all([stage.boundingBox(), input.boundingBox()]);
    expect(stageBox).not.toBeNull();
    expect(inputBox).not.toBeNull();
    expect(inputBox!.x).toBeGreaterThan(stageBox!.x + stageBox!.width - 1);
  });

  test("status bar populates within 8s", async ({ page }) => {
    const statusBar = page.locator("text=/LLM:/").first();
    await expect(statusBar).toBeVisible({ timeout: 10_000 });
    await expect(page.locator("text=/工具:/").first()).toBeVisible();
  });

  test("chat round-trip: 你好 → mock greet answer", async ({ page }) => {
    await page.getByLabel("对话模型").selectOption("mock");
    const input = chatInput(page);
    await input.fill("你好");
    await page.getByRole("button", { name: "发送" }).click();

    const chat = page.getByTestId("chat-panel");
    await expect(chat.getByText("你好", { exact: false }).first()).toBeVisible({ timeout: 5_000 });
    await expect(chat.getByText(/\[mock\] 收到：你好/)).toBeVisible({
      timeout: 15_000,
    });
  });

  test("shows understanding card and waits for material clarification", async ({ page }) => {
    await page.getByLabel("对话模型").selectOption("mock");
    const input = chatInput(page);
    await input.fill("部署到生产。");
    await page.getByRole("button", { name: "发送" }).click();

    const card = page.getByTestId("understanding-card");
    await expect(card).toBeVisible({ timeout: 15_000 });
    await expect(card).toContainText("等待补充");
    await expect(card).toContainText(/环境|集群|域名/);
  });

  test("task tree creates a conversation and switches its model", async ({ page }) => {
    await page.getByRole("button", { name: "任务", exact: true }).click();
    await expect(page.getByRole("button", { name: /新创建的任务/ })).toBeVisible();
    await page.getByRole("button", { name: "+ 任务" }).click();
    await expect(page.getByRole("button", { name: /新任务/ })).toBeVisible();

    const selector = page.getByLabel("对话模型");
    await selector.selectOption("mock");
    const input = chatInput(page);
    await input.fill("对比测试");
    await page.getByRole("button", { name: "发送" }).click();
    const chat = page.getByTestId("chat-panel");
    await expect(chat.getByText(/\[mock\] 收到：对比测试/)).toBeVisible({ timeout: 15_000 });
  });

  test("trajectory tab counts after chat", async ({ page }) => {
    await page.getByLabel("对话模型").selectOption("mock");
    const input = chatInput(page);
    await input.fill("hello");
    await page.getByRole("button", { name: "发送" }).click();

    const chat = page.getByTestId("chat-panel");
    await expect(chat.getByText(/\[mock\] 收到：hello/)).toBeVisible({ timeout: 15_000 });

    const trajectoryTab = page.getByRole("button", { name: /时间线/ });
    await expect(trajectoryTab).toBeVisible();
    await expect(trajectoryTab).toContainText(/\d+/, { timeout: 10_000 });
  });

  test("workspace workbench is present and workspace actions sit in the workspace column", async ({
    page,
  }) => {
    const stage = page.getByTestId("workspace-workbench");
    await expect(stage).toBeVisible();
    await expect(page.getByLabel("过滤或快速打开文件")).toBeVisible();
    await expect(page.getByRole("button", { name: "打开工作区", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "关闭工作区" })).toBeVisible();
    // 「打开工作区目录」在任务侧栏；切到任务页再断言。
    await page.getByRole("button", { name: "任务", exact: true }).click();
    await expect(page.getByRole("button", { name: "打开工作区目录" })).toBeVisible();
  });

  test("dormant tab shows '未启用' when not enabled", async ({ page }) => {
    await page.getByRole("button", { name: /Dormant/ }).click();
    await expect(page.getByText(/Dormant 子系统未启用/)).toBeVisible({ timeout: 5_000 });
    await expect(page.getByText(/OPENINTJ_DORMANT=1/)).toBeVisible();

    await page.getByRole("button", { name: /时间线/ }).click();
    await expect(page.getByText(/Dormant 子系统未启用/)).not.toBeVisible();
  });

  test("skills tab exposes enable controls when not enabled", async ({ page }) => {
    await page.getByRole("button", { name: /^技能/ }).click();
    const panel = page.getByTestId("skill-panel");
    await expect(panel.getByText(/技能系统未启用/)).toBeVisible({ timeout: 5_000 });
    await expect(panel.getByRole("button", { name: "启用技能系统" })).toBeVisible();
    await expect(panel.getByRole("button", { name: "开启自学习" })).toBeVisible();
  });
});
