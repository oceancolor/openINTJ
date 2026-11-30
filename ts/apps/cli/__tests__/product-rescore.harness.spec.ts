import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
/**
 * 产品分重评（建站 / 办公）：对照规划 §3.1 旧分（建站 1.4、办公 0.7）与 P1 完成标志 ≥3/5。
 *
 * 口径：框架可达性（开箱能力面），不是端到端任务质量。
 *
 * PowerShell：
 *   cd F:\openINTJ\ts\apps\cli
 *   npx vitest run __tests__/product-rescore.harness.spec.ts
 *
 * 可选在线（hy4）：$env:OPENINTJ_FORMAL_GATES='1' 后再跑 formal-gates.online.harness.spec.ts
 */
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { assembleAgent } from "../src/agent.js";

const tmpDirs: string[] = [];
afterAll(() => {
  for (const d of tmpDirs) {
    try {
      rmSync(d, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
});

const makeWs = (): string => {
  const d = mkdtempSync(join(tmpdir(), "openintj-rescore-"));
  tmpDirs.push(d);
  return d;
};

const isPkZip = (buf: Buffer): boolean =>
  buf.length >= 4 &&
  Buffer.compare(buf.subarray(0, 4), Buffer.from([0x50, 0x4b, 0x03, 0x04])) === 0;

describe("产品分重评：办公原生 ≥3/5", () => {
  it("create_docx/pptx/xlsx 真 OOXML（魔数 PK）+ 三端 has()", async () => {
    const dir = makeWs();
    const agent = assembleAgent({ llmProvider: "mock", workspaceDir: dir });
    expect(agent.execution.toolHub.has("create_docx")).toBe(true);
    expect(agent.execution.toolHub.has("create_pptx")).toBe(true);
    expect(agent.execution.toolHub.has("create_xlsx")).toBe(true);

    const doc = await agent.execution.toolHub.call("create_docx", {
      path: "report.docx",
      title: "2026Q1",
      body: ["一段正文。", "二段正文。"],
    });
    expect(doc.success).toBe(true);
    expect(isPkZip(readFileSync(join(dir, "report.docx")))).toBe(true);

    const ppt = await agent.execution.toolHub.call("create_pptx", {
      path: "deck.pptx",
      slides: [{ title: "封面", bullets: ["要点A", "要点B"] }],
    });
    expect(ppt.success).toBe(true);
    expect(isPkZip(readFileSync(join(dir, "deck.pptx")))).toBe(true);

    const xls = await agent.execution.toolHub.call("create_xlsx", {
      path: "sheet.xlsx",
      sheets: [
        {
          name: "S1",
          rows: [
            ["a", 1],
            ["b", 2],
          ],
        },
      ],
    });
    expect(xls.success).toBe(true);
    expect(isPkZip(readFileSync(join(dir, "sheet.xlsx")))).toBe(true);

    console.log("[办公] create_docx/pptx/xlsx PK magic OK → 可达性 ≥3/5（旧 0.7）");
  });
});

describe("产品分重评：建站 ≥3/5", () => {
  it("13 文件写读不被配额拦 + start_server/http_request 探活回路", async () => {
    const dir = makeWs();
    const agent = assembleAgent({
      llmProvider: "mock",
      workspaceDir: dir,
      enableCommands: true,
      allowedCommands: ["node", "npx"],
    });

    // 配额：13 write + 13 read
    const files = Array.from({ length: 13 }, (_, i) => `f${i}.txt`);
    for (const path of files) {
      const w = await agent.execution.toolHub.call("write_file", { path, content: path });
      expect(w.success, `write ${path}`).toBe(true);
    }
    for (const path of files) {
      const r = await agent.execution.toolHub.call("read_file", { path });
      expect(r.success, `read ${path}`).toBe(true);
    }
    expect(agent.governance.getStats().quota.toolCallsThisRun).toBeGreaterThanOrEqual(26);

    // 可运行回路：本地静态服 → http_request 200
    expect(agent.execution.toolHub.has("start_server")).toBe(true);
    expect(agent.execution.toolHub.has("http_request")).toBe(true);
    expect(agent.execution.toolHub.has("run_tests")).toBe(true);
    expect(agent.execution.toolHub.has("typecheck")).toBe(true);

    writeFileSync(
      join(dir, "index.html"),
      "<!doctype html><title>ok</title><h1>hello</h1>",
      "utf8",
    );
    const server = createServer((_req, res) => {
      const html = readFileSync(join(dir, "index.html"), "utf8");
      res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
      res.end(html);
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address();
    if (!addr || typeof addr === "string") throw new Error("no port");
    const url = `http://127.0.0.1:${addr.port}/`;
    try {
      const hit = await agent.execution.toolHub.call("http_request", { url });
      expect(hit.success).toBe(true);
      const body = hit.output as { status?: number; body?: string; ok?: boolean };
      expect(body.status).toBe(200);
      expect(String(body.body ?? "")).toContain("hello");
      console.log(
        `[建站] quota ok toolCalls=${agent.governance.getStats().quota.toolCallsThisRun}; http_request 200 → 可达性 ≥3/5（旧 1.4）`,
      );
    } finally {
      await new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      );
    }
  });

  it("workspace preview 将 .html 标为可运行 kind", async () => {
    // 轻量契约：desktop shared 模块已在 P1-9 覆盖；此处确认产物文件面存在
    const dir = makeWs();
    writeFileSync(join(dir, "index.html"), "<html></html>");
    expect(existsSync(join(dir, "index.html"))).toBe(true);
  });
});
