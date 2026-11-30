import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  CREDENTIAL_RING_PATH_ENV,
  FileCredentialRing,
  TENCENT_DOCS_RING_KEY,
  authContextFromOAuth,
} from "@openintj/shared";
import { afterEach, describe, expect, it, vi } from "vitest";
import { connectorsFromEnv } from "../src/env.js";
import {
  createTencentDocsOAuthProvider,
  tencentDocsOAuthFromEnv,
} from "../src/oauth/tencent-docs-oauth.js";
import {
  createTencentDocsConnector,
  createTencentDocsConnectorFromEnv,
  resolveTencentDocsSession,
} from "../src/tencent-docs.js";

describe("P3-5 Tencent Docs OAuth + live", () => {
  const dirs: string[] = [];
  afterEach(() => {
    for (const d of dirs.splice(0)) {
      try {
        rmSync(d, { recursive: true, force: true });
      } catch {
        /* ignore */
      }
    }
  });

  it("fail-closed without complete session", () => {
    expect(resolveTencentDocsSession({})).toBeUndefined();
    expect(
      resolveTencentDocsSession({
        OPENINTJ_TENCENT_DOCS_TOKEN: "tok",
        OPENINTJ_TENCENT_DOCS_CLIENT_ID: "cid",
      }),
    ).toBeUndefined();
    const c = createTencentDocsConnector({});
    expect(c.status().ok).toBe(false);
    expect(c.tools()).toHaveLength(0);
  });

  it("OAuth provider builds authorize URL and exchanges code", async () => {
    const fetchImpl = vi.fn(async () => ({
      ok: true,
      json: async () => ({
        access_token: "AT",
        refresh_token: "RT",
        expires_in: 3600,
        scope: "scope.doc.readonly,scope.user.info",
        user_id: "openid-1",
        token_type: "Bearer",
      }),
    })) as unknown as typeof fetch;

    const oauth = createTencentDocsOAuthProvider({
      clientId: "cid",
      clientSecret: "sec",
      redirectUri: "https://app.example/cb",
      fetchImpl,
    });
    const url = oauth.buildAuthorizeUrl({ state: "st" });
    expect(url).toContain("client_id=cid");
    expect(url).toContain("response_type=code");
    expect(url).toContain("new_login=1");

    const tokens = await oauth.exchangeAuthorizationCode("CODE");
    expect(tokens.accessToken).toBe("AT");
    expect(tokens.refreshToken).toBe("RT");
    expect(tokens.openId).toBe("openid-1");
    expect(tokens.scopes).toContain("scope.doc.readonly");

    const auth = oauth.toAuthContext(tokens);
    expect(auth).toEqual(
      authContextFromOAuth({
        openId: "openid-1",
        scopes: tokens.scopes,
        expiresAt: tokens.expiresAt,
      }),
    );
    expect(auth.source).toBe("oauth");
  });

  it("credential ring stores tokens without embedding in MCP JSON", () => {
    const dir = mkdtempSync(join(tmpdir(), "oi-ring-"));
    dirs.push(dir);
    const path = join(dir, "ring.json");
    const ring = new FileCredentialRing(path);
    ring.set(TENCENT_DOCS_RING_KEY, {
      accessToken: "secret-at",
      refreshToken: "secret-rt",
      openId: "oid",
    });
    const loaded = ring.get(TENCENT_DOCS_RING_KEY);
    expect(loaded?.accessToken).toBe("secret-at");
    const raw = readFileSync(path, "utf8");
    expect(raw).toContain("secret-at");
    expect(JSON.parse(raw)[TENCENT_DOCS_RING_KEY].openId).toBe("oid");
  });

  it("live list/get return evidence contentHash via mock OpenAPI", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/folders/")) {
        return {
          ok: true,
          json: async () => ({
            ret: 0,
            msg: "Succeed",
            data: { list: [{ ID: "doc1", title: "Hello", type: "doc" }] },
          }),
        };
      }
      if (url.includes("/metadata")) {
        return {
          ok: true,
          json: async () => ({
            ret: 0,
            data: { ID: "doc1", title: "Hello", url: "https://docs.qq.com/doc/doc1" },
          }),
        };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    }) as unknown as typeof fetch;

    const c = createTencentDocsConnector({
      session: { accessToken: "at", clientId: "cid", openId: "oid" },
      fetchImpl,
      auth: authContextFromOAuth({ openId: "oid" }),
    });
    expect(c.status().ok).toBe(true);
    expect((c.status() as { principalId?: string }).principalId).toBe("oid");

    const list = c.tools().find((t) => t.descriptor.name === "tencent_docs_list")!;
    const listOut = (await list.handler({ limit: 5 })) as {
      contentHash?: string;
      source?: string;
      ok?: boolean;
    };
    expect(listOut.ok).toBe(true);
    expect(listOut.source).toBe("live");
    expect(listOut.contentHash).toMatch(/^[a-f0-9]{16}$/);

    const get = c.tools().find((t) => t.descriptor.name === "tencent_docs_get")!;
    const getOut = (await get.handler({ docId: "doc1" })) as {
      contentHash?: string;
      docUrl?: string;
      source?: string;
    };
    expect(getOut.source).toBe("live");
    expect(getOut.docUrl).toContain("doc1");
    expect(getOut.contentHash).toBeTruthy();

    const listCall = (fetchImpl as unknown as ReturnType<typeof vi.fn>).mock.calls[0]?.[1] as {
      headers?: Record<string, string>;
    };
    expect(listCall.headers?.["Access-Token"]).toBe("at");
    expect(listCall.headers?.["Client-Id"]).toBe("cid");
    expect(listCall.headers?.["Open-Id"]).toBe("oid");
  });

  it("list/get fail-closed on HTTP or ret!=0", async () => {
    const fetchImpl = vi.fn(async () => ({
      ok: true,
      json: async () => ({ ret: 37019, msg: "token expired" }),
    })) as unknown as typeof fetch;
    const c = createTencentDocsConnector({
      session: { accessToken: "at", clientId: "cid", openId: "oid" },
      fetchImpl,
    });
    const list = c.tools().find((t) => t.descriptor.name === "tencent_docs_list")!;
    await expect(list.handler({})).rejects.toThrow(/ret=37019/);
  });

  it("connectorsFromEnv registers when env trio present", () => {
    const env = {
      OPENINTJ_TENCENT_DOCS_TOKEN: "at",
      OPENINTJ_TENCENT_DOCS_CLIENT_ID: "cid",
      OPENINTJ_TENCENT_DOCS_OPEN_ID: "oid",
    };
    const list = connectorsFromEnv(env);
    expect(list.some((c) => c.id === "tencent-docs")).toBe(true);
  });

  it("connectorsFromEnv uses credential ring tokens", () => {
    const dir = mkdtempSync(join(tmpdir(), "oi-ring-"));
    dirs.push(dir);
    const path = join(dir, "ring.json");
    new FileCredentialRing(path).set(TENCENT_DOCS_RING_KEY, {
      accessToken: "ring-at",
      openId: "ring-oid",
    });
    const env = {
      [CREDENTIAL_RING_PATH_ENV]: path,
      OPENINTJ_TENCENT_DOCS_CLIENT_ID: "cid",
    };
    const list = connectorsFromEnv(env);
    const docs = list.find((c) => c.id === "tencent-docs");
    expect(docs?.status().ok).toBe(true);
  });

  it("createTencentDocsConnectorFromEnv refreshes expired ring tokens", async () => {
    const dir = mkdtempSync(join(tmpdir(), "oi-ring-"));
    dirs.push(dir);
    const path = join(dir, "ring.json");
    new FileCredentialRing(path).set(TENCENT_DOCS_RING_KEY, {
      accessToken: "old",
      refreshToken: "RT",
      openId: "oid",
      expiresAt: Date.now() - 1000,
    });
    const fetchImpl = vi.fn(async () => ({
      ok: true,
      json: async () => ({
        access_token: "new-at",
        refresh_token: "new-rt",
        expires_in: 3600,
        user_id: "oid",
      }),
    })) as unknown as typeof fetch;

    const connector = await createTencentDocsConnectorFromEnv(
      {
        [CREDENTIAL_RING_PATH_ENV]: path,
        OPENINTJ_TENCENT_DOCS_CLIENT_ID: "cid",
        OPENINTJ_TENCENT_DOCS_CLIENT_SECRET: "sec",
        OPENINTJ_TENCENT_DOCS_REDIRECT_URI: "https://app/cb",
      },
      fetchImpl,
    );
    expect(connector?.status().ok).toBe(true);
    const updated = new FileCredentialRing(path).get(TENCENT_DOCS_RING_KEY);
    expect(updated?.accessToken).toBe("new-at");
  });

  it("tencentDocsOAuthFromEnv requires client trio", () => {
    expect(tencentDocsOAuthFromEnv({})).toBeUndefined();
    expect(
      tencentDocsOAuthFromEnv({
        OPENINTJ_TENCENT_DOCS_CLIENT_ID: "a",
        OPENINTJ_TENCENT_DOCS_CLIENT_SECRET: "b",
        OPENINTJ_TENCENT_DOCS_REDIRECT_URI: "https://cb",
      }),
    ).toBeDefined();
  });
});
