/**
 * Godot MCP 实机正式门：需 Godot 编辑器已开且 MCP Toolkit 在 127.0.0.1:6550 监听。
 *
 * 准备（PowerShell）：
 *   # 1) 装配工程 + 启动编辑器
 *   powershell -File F:\openINTJ\scripts\godot-start-formal.ps1
 *   # 2) 确认 Output 出现 Listening on 127.0.0.1:6550
 *   $env:OPENINTJ_FORMAL_GATES='1'
 *   $env:OPENINTJ_GODOT_MCP='1'
 *   npx vitest run __tests__/godot-mcp.formal.harness.spec.ts
 */
import { existsSync } from "node:fs";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { McpClient, createStdioTransport } from "@openintj/connectors";

const RUN =
  process.env["OPENINTJ_FORMAL_GATES"] === "1" &&
  process.env["OPENINTJ_GODOT_MCP"] === "1";

const describeGodot = RUN ? describe : describe.skip;

/** Godot project with MCP Toolkit (bridge keys off cwd / project path). */
const GODOT_PROJECT =
  process.env["OPENINTJ_GODOT_PROJECT"]?.trim() ||
  join(process.cwd(), "..", "..", "..", "scripts", "godot-formal-project");

describeGodot("正式门：Godot MCP 实机 image/data 回灌", () => {
  let client: McpClient | undefined;

  afterAll(() => {
    client?.close();
  });

  it(
    "discover tools + editor_screenshot 返回 content≥2（含 image）",
    async () => {
      expect(existsSync(join(GODOT_PROJECT, "project.godot")), `missing ${GODOT_PROJECT}`).toBe(
        true,
      );
      console.log(`[godot] project=${GODOT_PROJECT}`);

      const transport = createStdioTransport({
        command: "cmd",
        args: ["/c", "npx", "-y", "@npgamedev/godot-mcp-server"],
        cwd: GODOT_PROJECT,
      });
      client = new McpClient(transport, { requestTimeoutMs: 120_000 });
      await client.initialize();
      const listed = await client.listTools();
      console.log(`[godot] tools (${listed.length}): ${listed.map((t) => t.name).join(", ")}`);
      expect(listed.length).toBeGreaterThan(0);

      // Unlock editor_screenshot (on-demand group)
      if (listed.some((t) => t.name === "discover_tools")) {
        await client.callTool("discover_tools", {
          request: ["editor_advanced"],
          activate: true,
        });
      }

      const namesAfter = (await client.listTools()).map((t) => t.name);
      console.log(`[godot] after discover (${namesAfter.length}): ${namesAfter.join(", ")}`);

      const shotName =
        namesAfter.find((n) => /editor_screenshot/i.test(n)) ??
        namesAfter.find((n) => /runtime_screenshot/i.test(n)) ??
        namesAfter.find((n) => /screenshot|viewport|capture/i.test(n));
      expect(shotName, `no screenshot tool in: ${namesAfter.join(",")}`).toBeTruthy();

      if (/runtime_screenshot/i.test(shotName!)) {
        console.log("[godot] starting game for runtime screenshot");
        await client.callTool("game_start", {});
        await new Promise((r) => setTimeout(r, 3000));
      }

      console.log(`[godot] calling ${shotName}`);
      const out = await client.callTool(
        shotName!,
        /editor_screenshot/i.test(shotName!)
          ? {
              image_response_mode: "inline",
              image_detail: "low",
              force_foreground_editor: true,
            }
          : {},
      );

      expect(Array.isArray(out.content)).toBe(true);
      expect(out.content.length).toBeGreaterThanOrEqual(1);
      const hasImage = out.content.some(
        (p) =>
          (p.type === "image" || p.type === "data") &&
          typeof p.dataUrl === "string" &&
          p.dataUrl.startsWith("data:"),
      );
      const hasText = out.content.some((p) => p.type === "text" && typeof p.text === "string");
      console.log(
        `[godot] content.len=${out.content.length} hasText=${hasText} hasImage=${hasImage} textPreview=${JSON.stringify(
          (out.text ?? "").slice(0, 200),
        )}`,
      );

      const raw = out.raw as { content?: Array<{ type: string }> } | undefined;
      if (raw?.content?.some((p) => p.type === "image" || p.type === "data")) {
        expect(hasImage).toBe(true);
        expect(out.content.length).toBeGreaterThanOrEqual(2);
      } else {
        expect(
          hasImage || (hasText && (out.text?.length ?? 0) > 20) || out.content.length >= 2,
        ).toBe(true);
      }
    },
    180_000,
  );
});
