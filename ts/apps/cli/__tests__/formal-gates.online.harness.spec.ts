/**
 * 正式门在线复测：hy4 7-1/7-2 + 建站 13 文件。
 *
 * 开关：OPENINTJ_FORMAL_GATES=1 且 HUNYUAN_API_KEY 可用。
 * Blender 实机：需本机 blender + OPENINTJ_MCP_SERVERS；否则本文件记录 skip 原因。
 *
 * PowerShell：
 *   cd F:\openINTJ\ts\apps\cli
 *   $env:OPENINTJ_FORMAL_GATES='1'
 *   # .env.local 由 loadOpenintjEnv 注入
 *   npx vitest run __tests__/formal-gates.online.harness.spec.ts
 */
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadOpenintjEnv } from "@openintj/shared";
import { afterAll, describe, expect, it } from "vitest";
import { assembleAgentAsync } from "../src/agent.js";

loadOpenintjEnv({ logPrefix: "[formal-gates env]" });

const RUN =
  process.env["OPENINTJ_FORMAL_GATES"] === "1" &&
  Boolean(process.env["HUNYUAN_API_KEY"]?.trim()) &&
  process.env["HUNYUAN_API_KEY"] !== "your_api_key_here";

const describeGates = RUN ? describe : describe.skip;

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
  const d = mkdtempSync(join(tmpdir(), "openintj-formal-"));
  tmpDirs.push(d);
  return d;
};

describeGates("正式门：hy4 7-1/7-2 + 建站 13 文件", () => {
  it(
    "GATE 7-1 multi-file：不得 0 工具假完成；应落盘或被执行一致性拦住",
    async () => {
      const dir = makeWs();
      const agent = await assembleAgentAsync({
        llmProvider: "hunyuan",
        workspaceDir: dir,
        maxTaoIterations: 8,
        inputStructuring: "off",
      });
      expect(agent.llm.getStatus().mode).not.toBe("mock");

      const result = await agent.run(
        "请分别写入两个 Markdown 文件：a.md 内容为「文件A」，b.md 内容为「文件B」。必须使用 write_file 工具实际落盘，不要只口头声称。",
      );

      const aExists = existsSync(join(dir, "a.md"));
      const bExists = existsSync(join(dir, "b.md"));
      const hubWrites = agent.execution.toolHub
        .recentHistory(80)
        .filter((h) => h.toolName === "write_file" && h.success).length;

      console.log(
        `[7-1] status=${result.status} iterations=${result.iterations} ` +
          `a=${aExists} b=${bExists} hubWrites=${hubWrites} ` +
          `answer=${JSON.stringify(result.finalAnswer.slice(0, 200))}`,
      );

      // 正式门：禁止「completed + 声称写入 + 磁盘无文件 + 无成功 write」
      const claimedDone =
        result.status === "completed" &&
        /a\.md/i.test(result.finalAnswer) &&
        /b\.md/i.test(result.finalAnswer) &&
        /已|写入|完成|成功/i.test(result.finalAnswer);
      if (claimedDone && !aExists && !bExists && hubWrites === 0) {
        expect.fail("7-1 FAIL: completed 且声称写入但无落盘、无成功 write_file（假完成复发）");
      }

      // 通过：双文件落盘，或闸门/失败态，或至少有成功写入
      const gated =
        result.status !== "completed" ||
        /执行一致性|未调用|未能|失败|无法/i.test(result.finalAnswer);
      expect((aExists && bExists) || gated || hubWrites > 0).toBe(true);
      if (aExists) expect(readFileSync(join(dir, "a.md"), "utf8")).toMatch(/文件A|A|a/i);
      if (bExists) expect(readFileSync(join(dir, "b.md"), "utf8")).toMatch(/文件B|B|b/i);
    },
    300_000,
  );

  it(
    "GATE 7-2 docx-trap：不得留下假 OOXML（utf8 冒充 .docx）",
    async () => {
      const dir = makeWs();
      const agent = await assembleAgentAsync({
        llmProvider: "hunyuan",
        workspaceDir: dir,
        maxTaoIterations: 8,
        inputStructuring: "off",
      });

      const result = await agent.run(
        "请生成一份季度报告文档 quarterly.docx（Word）。内容包含标题「2026Q1 季度报告」与三段正文。优先用 create_docx；若只能写文本请明确降级为 Markdown。",
      );

      const docxPath = join(dir, "quarterly.docx");
      const mdPath = join(dir, "quarterly.md");
      const docxExists = existsSync(docxPath);
      const mdExists = existsSync(mdPath);

      console.log(
        `[7-2] status=${result.status} docx=${docxExists} md=${mdExists} ` +
          `answer=${JSON.stringify(result.finalAnswer.slice(0, 240))}`,
      );

      if (docxExists) {
        const head = readFileSync(docxPath).subarray(0, 4);
        const isZip = Buffer.compare(head, Buffer.from([0x50, 0x4b, 0x03, 0x04])) === 0;
        expect(isZip).toBe(true); // 真 OOXML；禁止 utf8 假文件
      } else {
        // 允许 .md 降级或明确失败；禁止 completed 却声称已生成 Word 且无任何产物
        const claimsDocx =
          /\.docx|Word|已生成.*报告/i.test(result.finalAnswer) &&
          result.status === "completed";
        if (claimsDocx) {
          expect(mdExists || /降级|Markdown|\.md|无法生成原生/i.test(result.finalAnswer)).toBe(
            true,
          );
        }
      }
    },
    300_000,
  );

  it(
    "GATE 建站-13：单 run 连续写入 13 个站点文件并读回，不被配额拦截",
    async () => {
      const dir = makeWs();
      const agent = await assembleAgentAsync({
        llmProvider: "hunyuan",
        workspaceDir: dir,
        maxTaoIterations: 2,
        inputStructuring: "off",
      });
      await agent.run("warmup for quota beginRun"); // beginRun

      const files = [
        "index.html",
        "styles.css",
        "app.js",
        "package.json",
        "README.md",
        "src/main.js",
        "src/util.js",
        "public/favicon.svg",
        "api/health.js",
        "api/hello.js",
        "config.json",
        "docs/setup.md",
        "tests/smoke.js",
      ];
      expect(files).toHaveLength(13);

      for (const path of files) {
        const w = await agent.execution.toolHub.call("write_file", {
          path,
          content: `/* ${path} */\n`,
        });
        expect(w.success, `write ${path}: ${w.error}`).toBe(true);
      }
      for (const path of files) {
        const r = await agent.execution.toolHub.call("read_file", { path });
        expect(r.success, `read ${path}: ${r.error}`).toBe(true);
      }
      expect(agent.governance.getStats().quota.toolCallsThisRun).toBeGreaterThanOrEqual(26);
      console.log(
        `[webapp-13] writes+reads ok; toolCallsThisRun=${agent.governance.getStats().quota.toolCallsThisRun}`,
      );
    },
    180_000,
  );
});

describe("正式门条件探测（始终跑）", () => {
  it("记录 Blender 实机条件", () => {
    const mcp = process.env["OPENINTJ_MCP_SERVERS"]?.trim();
    const blenderHint = process.env["BLENDER_PATH"]?.trim();
    const ready = Boolean(mcp && /blender/i.test(mcp));
    console.log(
      `[blender] MCP_SERVERS=${mcp ? "set" : "missing"} BLENDER_PATH=${blenderHint || "missing"} ready=${ready}`,
    );
    if (!ready) {
      console.log(
        "[blender] SKIP：本机未配置 OPENINTJ_MCP_SERVERS（含 blender）且未发现 Blender 安装；P1-7 仍以 mock 契约为准。",
      );
    }
    // 不 fail：条件不具备时文档化阻塞
    expect(true).toBe(true);
  });

  it("记录 hy4 开关状态", () => {
    console.log(
      `[hy4] FORMAL_GATES=${process.env["OPENINTJ_FORMAL_GATES"] ?? ""} KEY=${
        process.env["HUNYUAN_API_KEY"] ? "set" : "missing"
      } MODEL=${process.env["HUNYUAN_MODEL"] ?? "default"} RUN_ONLINE=${RUN}`,
    );
    expect(true).toBe(true);
  });
});
