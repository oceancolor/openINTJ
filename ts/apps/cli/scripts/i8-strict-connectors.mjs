/**
 * Strict I8: 腾讯文档 / MCP
 * 剧本：有凭证才跑 live；无凭证必须 fail-closed。
 *
 * 本机无 OPENINTJ_TENCENT_DOCS_* / OPENINTJ_MCP_SERVERS / 凭据环时，
 * 验收 = 产品 CLI 不注册工具 + 连接器层明确 fail-closed。
 */
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const artifactRoot = process.env.OPENINTJ_I8_DIR?.trim() || "E:\\forINTJwork\\i8-strict";
mkdirSync(artifactRoot, { recursive: true });
const reportPath = join(artifactRoot, "i8-strict-report.json");

// Strip any ambient docs/MCP credentials for the fail-closed lane.
for (const k of Object.keys(process.env)) {
  if (
    k.startsWith("OPENINTJ_TENCENT_DOCS_") ||
    k === "OPENINTJ_MCP_SERVERS" ||
    k === "OPENINTJ_CREDENTIAL_RING_PATH"
  ) {
    delete process.env[k];
  }
}
process.env.OPENINTJ_SKIP_ABI_FIX = "1";
process.env.LLM_PROVIDER = "mock";
process.env.EMBEDDING_PROVIDER = "mock";
process.env.EMBED_PROVIDER = "mock";
delete process.env.OPENINTJ_DATA_DIR;

const run = (args) =>
  new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      ["--import", "tsx", join(here, "../src/index.ts"), ...args],
      {
        env: { ...process.env },
        cwd: join(here, ".."),
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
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

const main = async () => {
  const { resolveTencentDocsSession, createTencentDocsConnector, connectorsFromEnv } = await import(
    "@openintj/connectors"
  );

  const noSession = resolveTencentDocsSession({}) === undefined;
  const incomplete = resolveTencentDocsSession({
    OPENINTJ_TENCENT_DOCS_TOKEN: "tok-only",
    OPENINTJ_TENCENT_DOCS_CLIENT_ID: "cid",
  });
  const bare = createTencentDocsConnector({});
  const fromEnv = connectorsFromEnv(process.env);
  const docsFromEnv = fromEnv.filter((c) => c.id === "tencent-docs");
  const mcpFromEnv = fromEnv.filter((c) => c.id.startsWith("mcp:") || c.kind === "mcp");

  const status = await run(["status", "--provider", "mock", "--embedding-provider", "mock"]);
  let statusBody;
  try {
    statusBody = JSON.parse(status.stdout);
  } catch {
    statusBody = { raw: status.stdout.slice(0, 500) };
  }
  const tools = Array.isArray(statusBody.tools) ? statusBody.tools : [];
  const docsTools = tools.filter((t) => String(t).startsWith("tencent_docs_"));
  const mcpTools = tools.filter(
    (t) => /^(mcp_|blender|godot)/i.test(String(t)) || String(t).includes("mcp"),
  );

  // Contract suite (mock OpenAPI) — supports fail-closed + happy path wiring
  const vitest = await new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      [
        join(here, "../../../node_modules/vitest/vitest.mjs"),
        "run",
        join(here, "../../../packages/connectors/__tests__/tencent-docs-live.spec.ts"),
      ],
      {
        env: { ...process.env },
        cwd: join(here, "../../../packages/connectors"),
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      stdout += d.toString();
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.on("error", reject);
    child.on("close", (code) =>
      resolve({ code, stdout: stdout.slice(-800), stderr: stderr.slice(-400) }),
    );
  });

  const credPresent = {
    OPENINTJ_TENCENT_DOCS_TOKEN: Boolean(process.env.OPENINTJ_TENCENT_DOCS_TOKEN),
    OPENINTJ_TENCENT_DOCS_CLIENT_ID: Boolean(process.env.OPENINTJ_TENCENT_DOCS_CLIENT_ID),
    OPENINTJ_TENCENT_DOCS_OPEN_ID: Boolean(process.env.OPENINTJ_TENCENT_DOCS_OPEN_ID),
    OPENINTJ_MCP_SERVERS: Boolean(process.env.OPENINTJ_MCP_SERVERS),
    OPENINTJ_CREDENTIAL_RING_PATH: Boolean(process.env.OPENINTJ_CREDENTIAL_RING_PATH),
  };

  const checks = {
    noCompleteSession: noSession,
    incompleteSessionRejected: incomplete === undefined,
    connectorStatusNotOk: bare.status().ok === false,
    connectorToolsEmpty: bare.tools().length === 0,
    envDoesNotRegisterDocs: docsFromEnv.length === 0,
    cliHasNoDocsTools: docsTools.length === 0,
    cliStatusOk: status.code === 0,
    unitTestsPass: vitest.code === 0,
  };

  const report = {
    ok: false,
    mode: "fail-closed",
    liveSkippedReason:
      "no OPENINTJ_TENCENT_DOCS_{TOKEN,CLIENT_ID,OPEN_ID} / credential ring / OPENINTJ_MCP_SERVERS on this machine",
    artifactRoot,
    credPresent,
    layerA_cliStatus: {
      code: status.code,
      toolCount: tools.length,
      docsTools,
      mcpishTools: mcpTools,
      stderrHead: status.stderr.slice(0, 400),
    },
    layerB_connectors: {
      noSession,
      incompleteRejected: incomplete === undefined,
      bareStatus: bare.status(),
      bareToolCount: bare.tools().length,
      fromEnvIds: fromEnv.map((c) => c.id),
      docsFromEnv: docsFromEnv.length,
      mcpFromEnv: mcpFromEnv.length,
    },
    layerC_unit: {
      code: vitest.code,
      stdoutTail: vitest.stdout,
      stderrTail: vitest.stderr,
    },
    checks,
    liveGate: "blocked_pending_credentials",
  };
  report.ok = Object.values(checks).every(Boolean);

  writeFileSync(reportPath, JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify(report, null, 2));
  process.exit(report.ok ? 0 : 1);
};

main().catch((err) => {
  const report = { ok: false, error: err instanceof Error ? err.stack : String(err) };
  writeFileSync(reportPath, JSON.stringify(report, null, 2), "utf8");
  console.error(JSON.stringify(report, null, 2));
  process.exit(1);
});
