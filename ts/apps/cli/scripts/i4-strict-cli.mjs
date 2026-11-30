/**
 * Strict I4: product CLI surface only.
 * openintj chat (fixture shadow) → memory candidates → approve/reject → memory status
 */
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const cliEntry = join(here, "../dist/index.js");
const dataDir =
  process.env.OPENINTJ_DATA_DIR?.trim() || mkdtempSync(join(tmpdir(), "openintj-i4-strict-"));
const reportPath = join(dataDir, "i4-strict-report.json");

const runCli = (args, envExtra = {}) =>
  new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [cliEntry, ...args], {
      env: {
        ...process.env,
        OPENINTJ_DATA_DIR: dataDir,
        OPENINTJ_MEMORY_WRITER: "fixture",
        OPENINTJ_MEMORY_AUTO_APPLY: "0",
        OPENINTJ_SKIP_ABI_FIX: "1",
        LLM_PROVIDER: "mock",
        ...envExtra,
      },
      cwd: join(here, ".."),
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      stdout += d.toString();
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const main = async () => {
  const status0 = await runCli(["memory", "status"]);
  const chat1 = await runCli([
    "chat",
    "--provider",
    "mock",
    "--embedding-provider",
    "mock",
    "记住：I4 严标事实 — 周五发布窗口",
  ]);
  const chat2 = await runCli([
    "chat",
    "--provider",
    "mock",
    "--embedding-provider",
    "mock",
    "我喜欢 深色主题用于 I4 严标人审",
  ]);

  let candidatesPayload = null;
  for (let i = 0; i < 40; i++) {
    const listed = await runCli(["memory", "candidates", "--limit", "20"]);
    try {
      candidatesPayload = JSON.parse(listed.stdout);
    } catch {
      candidatesPayload = { total: 0, candidates: [], raw: listed.stdout, stderr: listed.stderr };
    }
    if (
      (candidatesPayload.candidates ?? []).filter((c) => c.status === "shadow_only").length >= 2
    ) {
      break;
    }
    await sleep(250);
  }

  const shadowOnly = (candidatesPayload?.candidates ?? []).filter(
    (c) => c.status === "shadow_only",
  );
  if (shadowOnly.length < 2) {
    const report = {
      ok: false,
      stage: "candidates",
      dataDir,
      status0: { code: status0.code, stdout: status0.stdout, stderr: status0.stderr },
      chat1: {
        code: chat1.code,
        stdout: chat1.stdout.slice(0, 200),
        stderr: chat1.stderr.slice(0, 400),
      },
      chat2: {
        code: chat2.code,
        stdout: chat2.stdout.slice(0, 200),
        stderr: chat2.stderr.slice(0, 400),
      },
      candidatesPayload,
    };
    writeFileSync(reportPath, JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));
    process.exit(1);
  }

  const [a, b] = shadowOnly;
  const approved = await runCli(["memory", "approve", a.candidateId]);
  const rejected = await runCli(["memory", "reject", b.candidateId]);
  const status1 = await runCli(["memory", "status"]);
  const listedAfter = await runCli(["memory", "candidates", "--limit", "50"]);

  let statusBody;
  let afterBody;
  let approveBody;
  let rejectBody;
  try {
    statusBody = JSON.parse(status1.stdout);
  } catch {
    statusBody = { raw: status1.stdout };
  }
  try {
    afterBody = JSON.parse(listedAfter.stdout);
  } catch {
    afterBody = { raw: listedAfter.stdout };
  }
  try {
    approveBody = JSON.parse(approved.stdout);
  } catch {
    approveBody = { raw: approved.stdout, stderr: approved.stderr };
  }
  try {
    rejectBody = JSON.parse(rejected.stdout);
  } catch {
    rejectBody = { raw: rejected.stdout, stderr: rejected.stderr };
  }

  const review = statusBody.review ?? {};
  const ok =
    approveBody.status === "applied" &&
    (rejectBody.status === "dismissed" || rejectBody.status === "rejected") &&
    review.applied >= 1 &&
    review.dismissed >= 1 &&
    (review.shadowOnly ?? 0) === 0 &&
    review.reviewed >= 2;

  const report = {
    ok,
    dataDir,
    reportPath,
    via: "cli-bin: chat + memory status/candidates/approve/reject",
    approveBody,
    rejectBody,
    review,
    stillPending: (afterBody.candidates ?? []).filter((c) => c.status === "shadow_only").length,
    chatCodes: [chat1.code, chat2.code],
  };
  writeFileSync(reportPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  process.exit(ok ? 0 : 1);
};

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
