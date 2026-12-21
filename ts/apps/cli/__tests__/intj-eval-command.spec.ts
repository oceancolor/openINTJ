import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Command } from "commander";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { evaluateIntjFile, registerIntjEval } from "../src/intj-eval-command.js";

let dir: string;
let file: string;
beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), "openintj-intj-eval-"));
  file = join(dir, "sample.json");
});
afterAll(async () => {
  if (dir) await rm(dir, { recursive: true, force: true });
});

describe("eval-intj", () => {
  it("scores the synthetic examples and prints only the aggregate", async () => {
    const fixture = fileURLToPath(new URL("../fixtures/intj.synthetic.json", import.meta.url));
    const program = new Command();
    registerIntjEval(program);
    const stdout = vi.spyOn(process.stdout, "write").mockReturnValue(true);
    try {
      await program.parseAsync(["eval-intj", fixture], { from: "user" });
      expect(stdout).toHaveBeenCalledTimes(1);
      const json = String(stdout.mock.calls[0]?.[0]);
      expect(json).not.toMatch(/迁移|快照|签约|finalAnswer|restore/);
      expect(JSON.parse(json)).toMatchObject({
        runs: 3,
        fillerRatio: { numerator: 14, denominator: 52 },
        assumptionRecall: { rate: 2 / 3 },
        planAdherence: { rate: 0.5 },
        taskClosure: { rate: 1 / 3 },
        blockedRuns: 1,
        replanRuns: 1,
      });
    } finally {
      stdout.mockRestore();
    }
  });

  it("accepts a UTF-8 BOM and preserves unmeasured rates", async () => {
    await writeFile(file, '\uFEFF[{"finalAnswer":"已完成。","steps":[],"events":[]}]');
    const result = await evaluateIntjFile(file);
    expect(result.taskClosure.rate).toBeNull();
    expect(result.assumptionRecall.rate).toBeNull();
  });

  it("rejects malformed input without leaking private content or paths", async () => {
    const program = new Command();
    registerIntjEval(program);
    await writeFile(file, '[{"finalAnswer":PRIVATE_CONTENT}]');
    const stderr = vi.spyOn(process.stderr, "write").mockReturnValue(true);
    const originalExitCode = process.exitCode;
    try {
      await program.parseAsync(["eval-intj", file], { from: "user" });
      expect(process.exitCode).toBe(1);
      expect(stderr).toHaveBeenCalledTimes(1);
      expect(stderr.mock.calls[0]?.[0]).toBe("[eval-intj] 需要有效的 UTF-8 JSON\n");
    } finally {
      process.exitCode = originalExitCode;
      stderr.mockRestore();
    }
  });

  it.each([
    { finalAnswer: 42 },
    { assumptions: [null] },
    { expectedAssumptions: [[]] },
    { completed: "true" },
    { steps: [{ id: "x" }] },
    { events: [{ id: "x", status: "completed" }] },
    { steps: [{ id: "x", dependencies: [] }], events: [{ id: "x", status: "success" }] },
    {
      steps: [{ id: "x", dependencies: [] }],
      events: [{ id: "x", status: "completed", accepted: 1 }],
    },
  ])("rejects malformed field types in row 2 (%#)", async (invalid) => {
    await writeFile(
      file,
      JSON.stringify([{ finalAnswer: "" }, { finalAnswer: "隐私", ...invalid }]),
    );
    await expect(evaluateIntjFile(file)).rejects.toThrow("第 2 条记录不符合 IntjEvalInput 格式");
  });

  it("bounds file size and row count and fails closed on invalid UTF-8", async () => {
    await writeFile(file, Buffer.alloc(2 * 1024 * 1024 + 1));
    await expect(evaluateIntjFile(file)).rejects.toThrow("2 MiB");
    await writeFile(file, JSON.stringify(Array(1001).fill({ finalAnswer: "" })));
    await expect(evaluateIntjFile(file)).rejects.toThrow("1000");
    await writeFile(file, Buffer.from([0xff, 0xfe, 0x5b, 0x5d]));
    await expect(evaluateIntjFile(file)).rejects.toThrow("UTF-8");
    await expect(evaluateIntjFile(dir)).rejects.toThrow("普通文件");
  });
});
