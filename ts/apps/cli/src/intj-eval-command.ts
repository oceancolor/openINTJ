import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { TextDecoder } from "node:util";
import { type IntjEvalInput, type IntjEvalReport, evaluateIntjBatch } from "@openintj/shared";
import type { Command } from "commander";

const MAX_BYTES = 2 * 1024 * 1024;
const MAX_RUNS = 1000;
const statuses = new Set(["completed", "blocked", "replan", "failed", "skipped"]);

const record = (x: unknown): x is Record<string, unknown> =>
  typeof x === "object" && x !== null && !Array.isArray(x);
const label = (x: unknown): boolean =>
  typeof x === "string" && x.length <= 1024 && x.trim().length > 0;
const list = (x: unknown, test: (entry: unknown) => boolean): boolean =>
  Array.isArray(x) && x.length <= 128 && x.every(test);

const isRun = (row: unknown): row is IntjEvalInput => {
  if (!record(row) || typeof row.finalAnswer !== "string") return false;
  if (row.completed !== undefined && typeof row.completed !== "boolean") return false;
  if (row.assumptions !== undefined && !list(row.assumptions, label)) return false;
  if (
    row.expectedAssumptions !== undefined &&
    !list(
      row.expectedAssumptions,
      (ref) => label(ref) || (Array.isArray(ref) && ref.length > 0 && list(ref, label)),
    )
  )
    return false;
  if (
    row.steps !== undefined &&
    !list(row.steps, (step) => record(step) && label(step.id) && list(step.dependencies, label))
  )
    return false;
  return (
    row.events === undefined ||
    (Array.isArray(row.events) &&
      (!row.events.length || (Array.isArray(row.steps) && row.steps.length > 0)) &&
      list(
        row.events,
        (event) =>
          record(event) &&
          label(event.id) &&
          typeof event.status === "string" &&
          statuses.has(event.status) &&
          (event.accepted === undefined || typeof event.accepted === "boolean"),
      ))
  );
};

// 不输出原文、文件名、JSON 解析器的输入片段或系统异常。
class EvalInputError extends Error {}

export const evaluateIntjFile = async (path: string): Promise<IntjEvalReport> => {
  let bytes: Buffer;
  try {
    const info = await stat(path);
    if (!info.isFile() || info.size > MAX_BYTES)
      throw new EvalInputError("需要不超过 2 MiB 的普通文件");
    // 即使记录在 stat 后继续增长，读取量也有上限。
    const chunks: Buffer[] = [];
    for await (const chunk of createReadStream(path, { end: MAX_BYTES })) chunks.push(chunk);
    bytes = Buffer.concat(chunks);
    if (bytes.length > MAX_BYTES) throw new EvalInputError("文件超过 2 MiB");
  } catch (error) {
    if (error instanceof EvalInputError) throw error;
    throw new EvalInputError("无法读取评测文件");
  }
  let data: unknown;
  try {
    data = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
  } catch {
    throw new EvalInputError("需要有效的 UTF-8 JSON");
  }
  if (!Array.isArray(data) || data.length > MAX_RUNS) {
    throw new EvalInputError("需要最多 1000 条记录的 JSON 数组");
  }
  const inputs = data.map((row: unknown, i) => {
    if (!isRun(row)) throw new EvalInputError(`第 ${i + 1} 条记录不符合 IntjEvalInput 格式`);
    return row;
  });
  return evaluateIntjBatch(inputs);
};

export const registerIntjEval = (program: Command): void => {
  program
    .command("eval-intj")
    .description("离线评估 INTJ 行为指标，不调用模型")
    .argument("<file>", "UTF-8 JSON 数组，最多 2 MiB / 1000 条 IntjEvalInput 记录")
    .action(async (path: string) => {
      try {
        const report = await evaluateIntjFile(path);
        process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
      } catch (error) {
        const message = error instanceof EvalInputError ? error.message : "评测失败";
        process.stderr.write(`[eval-intj] ${message}\n`);
        process.exitCode = 1;
      }
    });
};
