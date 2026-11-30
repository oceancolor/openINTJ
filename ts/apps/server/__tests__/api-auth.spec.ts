import { afterEach, describe, expect, it } from "vitest";
import { assembleServerAgent } from "../src/agent.js";
import {
  API_TOKEN_ENV,
  INBOUND_TOKEN_ENV,
  assertInboundBindSafe,
  resolveApiToken,
} from "../src/inbound.js";
import { buildApp } from "../src/routes.js";

describe("P2-2 api auth", () => {
  const prevApi = process.env[API_TOKEN_ENV];
  const prevInbound = process.env[INBOUND_TOKEN_ENV];

  afterEach(() => {
    if (prevApi === undefined) delete process.env[API_TOKEN_ENV];
    else process.env[API_TOKEN_ENV] = prevApi;
    if (prevInbound === undefined) delete process.env[INBOUND_TOKEN_ENV];
    else process.env[INBOUND_TOKEN_ENV] = prevInbound;
  });

  it("resolveApiToken falls back to inbound token", () => {
    delete process.env[API_TOKEN_ENV];
    process.env[INBOUND_TOKEN_ENV] = "shared-secret";
    expect(resolveApiToken()).toBe("shared-secret");
  });

  it("non-loopback requires api or inbound token", () => {
    delete process.env[API_TOKEN_ENV];
    delete process.env[INBOUND_TOKEN_ENV];
    expect(assertInboundBindSafe("0.0.0.0")).toMatch(/P2-2/);
    process.env[API_TOKEN_ENV] = "api-secret";
    expect(assertInboundBindSafe("0.0.0.0")).toBeUndefined();
  });

  it("/api/* requires bearer when token set; /healthz stays open", async () => {
    process.env[API_TOKEN_ENV] = "api-secret";
    const agent = await assembleServerAgent({ llmProvider: "mock" });
    try {
      const app = buildApp(agent);
      const health = await app.request("/healthz");
      expect(health.status).toBe(200);

      const denied = await app.request("/api/status");
      expect(denied.status).toBe(401);

      const ok = await app.request("/api/status", {
        headers: { Authorization: "Bearer api-secret" },
      });
      expect(ok.status).toBe(200);
    } finally {
      await agent.close();
    }
  });

  it("P3-3: AuthContext principal is attached on authenticated /api/status", async () => {
    process.env[API_TOKEN_ENV] = "api-secret";
    process.env["OPENINTJ_API_PRINCIPAL"] = "wave1-user";
    const agent = await assembleServerAgent({ llmProvider: "mock" });
    try {
      const app = buildApp(agent);
      const ok = await app.request("/api/status", {
        headers: { Authorization: "Bearer api-secret" },
      });
      expect(ok.status).toBe(200);
      const body = (await ok.json()) as { auth?: { principalId?: string; source?: string } };
      expect(body.auth?.principalId).toBe("wave1-user");
      expect(body.auth?.source).toBe("api_token");
    } finally {
      delete process.env["OPENINTJ_API_PRINCIPAL"];
      await agent.close();
    }
  });
});
