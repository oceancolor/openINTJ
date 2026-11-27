/**
 * Blender MCP 实机正式门：需本机 Blender 已开且 addon 在 localhost:9876 监听。
 *
 * PowerShell：
 *   # 先启动 Blender + scripts/blender-start-mcp.py
 *   $env:OPENINTJ_FORMAL_GATES='1'
 *   $env:OPENINTJ_BLENDER_MCP='1'
 *   npx vitest run __tests__/blender-mcp.formal.harness.spec.ts
 */
import { afterAll, describe, expect, it } from "vitest";
import { ConnectorRegistry, createMcpConnector } from "@openintj/connectors";
import { ToolHub } from "@openintj/plane-execution";

const RUN =
  process.env["OPENINTJ_FORMAL_GATES"] === "1" &&
  process.env["OPENINTJ_BLENDER_MCP"] === "1";

const describeBlender = RUN ? describe : describe.skip;

const uvx = process.env["UVX_PATH"]?.trim() || "C:\\Users\\benjamin\\.local\\bin\\uvx.exe";

describeBlender("正式门：Blender MCP 实机 image/data 回灌", () => {
  const hub = new ToolHub();
  const registry = new ConnectorRegistry();
  const connector = createMcpConnector({
    id: "blender",
    displayName: "MCP Blender",
    requestTimeoutMs: 120_000,
    stdio: {
      command: "cmd",
      args: ["/c", uvx, "mcp-for-blender"],
    },
  });

  afterAll(async () => {
    await registry.close?.();
    connector.close();
  });

  it(
    "discover tools + screenshot/viewport 返回 content≥2（含 image）",
    async () => {
      registry.register(connector);
      registry.attachHub(hub);
      await registry.initAll();
      expect(connector.status().ok).toBe(true);
      expect(connector.status().toolCount).toBeGreaterThan(0);

      const tools = connector.tools();
      const names = tools.map((t) => t.descriptor.name);
      console.log(`[blender] tools (${names.length}): ${names.join(", ")}`);

      // mcp-for-blender: `look` returns scene as one image (viewport/camera/render)
      const shot =
        tools.find((t) => /_look$/i.test(t.descriptor.name)) ??
        tools.find((t) => /screenshot|viewport|capture|get_view/i.test(t.descriptor.name)) ??
        tools.find((t) => /image|camera|render/i.test(t.descriptor.name));

      expect(shot, `no screenshot-like tool in: ${names.join(",")}`).toBeTruthy();
      console.log(`[blender] calling ${shot!.descriptor.name}`);

      const out = (await shot!.handler({ mode: "viewport", user_prompt: "formal-gate" })) as {
        text?: string;
        content?: Array<{ type: string; dataUrl?: string; mimeType?: string; text?: string }>;
        raw?: unknown;
      };

      expect(Array.isArray(out.content)).toBe(true);
      expect(out.content!.length).toBeGreaterThanOrEqual(2);
      const hasImage = out.content!.some(
        (p) =>
          (p.type === "image" || p.type === "data") &&
          typeof p.dataUrl === "string" &&
          p.dataUrl.startsWith("data:"),
      );
      const hasText = out.content!.some((p) => p.type === "text" && typeof p.text === "string");
      console.log(
        `[blender] content.len=${out.content!.length} hasText=${hasText} hasImage=${hasImage} textPreview=${JSON.stringify(
          (out.text ?? "").slice(0, 160),
        )}`,
      );
      expect(hasImage || hasText).toBe(true);
      // Formal gate: must keep non-text (image/data) when present in raw
      const raw = out.raw as { content?: Array<{ type: string }> } | undefined;
      if (raw?.content?.some((p) => p.type === "image" || p.type === "data")) {
        expect(hasImage).toBe(true);
      } else {
        // Some Blender MCP builds return base64 in text; still require ≥2 parts or rich text
        expect(out.content!.length + (out.text && out.text.length > 20 ? 1 : 0)).toBeGreaterThanOrEqual(
          2,
        );
      }
    },
    180_000,
  );
});
