import { serve, type ServerType } from "@hono/node-server";
import type { LlmProviderId } from "@openintj/model-runtime";
import { loadOpenintjEnv, summarizeLlmEnv } from "@openintj/shared";
import { assembleServerAgent, type ServerAgent } from "./agent.js";
import {
  API_TOKEN_ENV,
  assertInboundBindSafe,
  INBOUND_TOKEN_ENV,
  isLoopbackHost,
  resolveApiToken,
  resolveInboundToken,
} from "./inbound.js";
import { buildApp } from "./routes.js";

export interface StartServerOpts {
  host?: string;
  port?: number;
  llmProvider?: LlmProviderId;
  /** Skip loadOpenintjEnv (tests / already-loaded hosts). */
  skipEnvLoad?: boolean;
}

export interface StartedServer {
  agent: ServerAgent;
  host: string;
  port: number;
  inboundAuth: boolean;
  close: () => Promise<void>;
}

/**
 * P2-1 daemon entry: assemble agent, start scheduler, bind HTTP.
 * Non-loopback HOST requires OPENINTJ_API_TOKEN or OPENINTJ_INBOUND_TOKEN.
 */
export const startServer = async (opts: StartServerOpts = {}): Promise<StartedServer> => {
  if (!opts.skipEnvLoad) {
    loadOpenintjEnv({ logPrefix: "[OpenINTJ server env]" });
  }

  const host = opts.host ?? process.env["HOST"] ?? "127.0.0.1";
  const port = opts.port ?? Number.parseInt(process.env["PORT"] ?? "8788", 10);
  const bindError = assertInboundBindSafe(host);
  if (bindError) {
    throw new Error(bindError);
  }

  const provider =
    opts.llmProvider ??
    (process.env["LLM_PROVIDER"] as LlmProviderId | undefined) ??
    "auto";
  const envSummary = summarizeLlmEnv();
  console.log(`[OpenINTJ server] llm: ${envSummary.summary}`);
  if (provider === "hunyuan" && !envSummary.hunyuan.hasKey) {
    console.warn(
      "[OpenINTJ server] LLM_PROVIDER=hunyuan 但未读到 HUNYUAN_API_KEY —— strict 模式将报错（不再静默 mock）。",
    );
  }
  if (
    (provider === "kimi" || provider === "minimax" || provider === "glm") &&
    !envSummary[provider].hasKey
  ) {
    console.warn(
      `[OpenINTJ server] LLM_PROVIDER=${provider} 但未读到对应 API key —— strict 模式将报错（不再静默 mock）。`,
    );
  }

  const agent = await assembleServerAgent({ llmProvider: provider });
  const status = await agent.status();
  console.log(
    `[OpenINTJ server] product-behavior: version=${status.productBehavior.version} cohort=${status.productBehavior.cohort}`,
  );
  console.log(
    `[OpenINTJ server] taskpool: requested=${status.taskPool.requested} active=${status.taskPool.active} classifier=${status.taskPool.classifierEnabled} reason=${status.taskPool.reason} precedence=${status.taskPool.precedence}`,
  );

  const inboundAuth = Boolean(resolveInboundToken());
  const apiAuth = Boolean(resolveApiToken());
  console.log(
    `[OpenINTJ server] inbound: /inbound/v1 read-only; auth=${inboundAuth ? "token" : "open(local)"}`,
  );
  console.log(
    `[OpenINTJ server] api: /api/*; auth=${apiAuth ? "token" : "open(local)"}` +
      `${isLoopbackHost(host) ? "" : ` (non-loopback; ${API_TOKEN_ENV}|${INBOUND_TOKEN_ENV} required)`}`,
  );

  const app = buildApp(agent);

  agent.scheduler.on((event) => {
    if (event.kind === "fired" || event.kind === "failed") {
      console.log(
        `[OpenINTJ server] schedule ${event.kind}: ${event.job.title} (${event.job.id})${event.error ? ` — ${event.error}` : ""}`,
      );
    }
  });
  agent.scheduler.start();

  void agent.initConnectors().then(() => {
    const failed = agent.connectors.statuses().filter((s) => !s.ok);
    for (const s of failed) {
      console.warn(`[OpenINTJ server] connector ${s.id} failed: ${s.detail ?? "unknown"}`);
    }
  });

  let httpServer: ServerType | undefined;
  const listening = await new Promise<{ address: string; port: number }>((resolve, reject) => {
    try {
      httpServer = serve({ fetch: app.fetch, hostname: host, port }, (info) => {
        console.log(
          `OpenINTJ server listening on http://${info.address}:${info.port} (provider=${provider}, productBehavior=${status.productBehavior.cohort})`,
        );
        console.log(
          `  inbound: http://${info.address}:${info.port}/inbound/v1/healthz` +
            (inboundAuth ? " (Bearer required for non-healthz)" : ""),
        );
        resolve({ address: String(info.address), port: info.port });
      });
    } catch (error) {
      reject(error);
    }
  });

  return {
    agent,
    host: listening.address,
    port: listening.port,
    inboundAuth,
    close: async () => {
      try {
        agent.scheduler.stop();
      } catch {
        // ignore
      }
      await new Promise<void>((resolve) => {
        if (!httpServer) {
          resolve();
          return;
        }
        httpServer.close(() => resolve());
      });
      await agent.close();
    },
  };
};
