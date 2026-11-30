import { afterEach, describe, expect, it } from "vitest";
import { assembleServerAgent } from "../src/agent.js";
import {
  INBOUND_TOKEN_ENV,
  assertInboundBindSafe,
  isLoopbackHost,
  resolveInboundToken,
} from "../src/inbound.js";
import { buildApp } from "../src/routes.js";

describe("P2-1 inbound helpers", () => {
  it("isLoopbackHost recognizes common loopbacks", () => {
    expect(isLoopbackHost("127.0.0.1")).toBe(true);
    expect(isLoopbackHost("localhost")).toBe(true);
    expect(isLoopbackHost("::1")).toBe(true);
    expect(isLoopbackHost("[::1]")).toBe(true);
    expect(isLoopbackHost("0.0.0.0")).toBe(false);
    expect(isLoopbackHost("192.168.1.10")).toBe(false);
  });

  it("assertInboundBindSafe refuses non-loopback without token", () => {
    const env = { ...process.env };
    delete env[INBOUND_TOKEN_ENV];
    expect(assertInboundBindSafe("0.0.0.0", env)).toMatch(/OPENINTJ_(API|INBOUND)_TOKEN/);
    expect(assertInboundBindSafe("127.0.0.1", env)).toBeUndefined();
    env[INBOUND_TOKEN_ENV] = "secret-token";
    expect(assertInboundBindSafe("0.0.0.0", env)).toBeUndefined();
  });

  it("resolveInboundToken trims empty", () => {
    expect(resolveInboundToken({ [INBOUND_TOKEN_ENV]: "  " })).toBeUndefined();
    expect(resolveInboundToken({ [INBOUND_TOKEN_ENV]: " abc " })).toBe("abc");
  });
});

describe("P2-1 inbound token middleware", () => {
  const prev = process.env[INBOUND_TOKEN_ENV];

  afterEach(() => {
    if (prev === undefined) delete process.env[INBOUND_TOKEN_ENV];
    else process.env[INBOUND_TOKEN_ENV] = prev;
  });

  it("without token: whitelist stays open", async () => {
    delete process.env[INBOUND_TOKEN_ENV];
    const agent = await assembleServerAgent({ llmProvider: "mock" });
    try {
      const app = buildApp(agent);
      const status = await app.request("/inbound/v1/status");
      expect(status.status).toBe(200);
    } finally {
      await agent.close();
    }
  });

  it("with token: healthz open; other inbound routes need Bearer", async () => {
    process.env[INBOUND_TOKEN_ENV] = "test-inbound-secret";
    const agent = await assembleServerAgent({ llmProvider: "mock" });
    try {
      const app = buildApp(agent);
      const health = await app.request("/inbound/v1/healthz");
      expect(health.status).toBe(200);

      const denied = await app.request("/inbound/v1/status");
      expect(denied.status).toBe(401);

      const ok = await app.request("/inbound/v1/status", {
        headers: { Authorization: "Bearer test-inbound-secret" },
      });
      expect(ok.status).toBe(200);

      const okHeader = await app.request("/inbound/v1/schedules", {
        headers: { "X-OpenINTJ-Inbound-Token": "test-inbound-secret" },
      });
      expect(okHeader.status).toBe(200);

      const candidates = await app.request("/inbound/v1/memory/candidates", {
        headers: { Authorization: "Bearer test-inbound-secret" },
      });
      // 503 without canonical is fine; must not be 401
      expect([200, 503]).toContain(candidates.status);
    } finally {
      await agent.close();
    }
  });
});
