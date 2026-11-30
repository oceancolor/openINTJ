import { describe, expect, it } from "vitest";
import {
  API_PRINCIPAL_ENV,
  API_TOKEN_ENV,
  INBOUND_TOKEN_ENV,
  authContextFromOAuth,
  localAuthContext,
  resolveAuthContextFromBearer,
  resolveCredential,
} from "../src/auth-context.js";

describe("P3-3 AuthContext / credential ring", () => {
  it("resolveCredential reads env by name only", () => {
    expect(resolveCredential({ envVar: "MISSING" }, {})).toBeUndefined();
    expect(resolveCredential({ envVar: "TOK" }, { TOK: " secret " })).toBe("secret");
  });

  it("bearer maps to principal when token matches", () => {
    const env = {
      [API_TOKEN_ENV]: "api-secret",
      [API_PRINCIPAL_ENV]: "alice",
    };
    expect(resolveAuthContextFromBearer("wrong", env)).toBeUndefined();
    expect(resolveAuthContextFromBearer("api-secret", env)).toEqual({
      principalId: "alice",
      source: "api_token",
    });
  });

  it("falls back to inbound token source", () => {
    const env = { [INBOUND_TOKEN_ENV]: "in-secret" };
    expect(resolveAuthContextFromBearer("in-secret", env)).toEqual({
      principalId: "local-api",
      source: "inbound_token",
    });
  });

  it("localAuthContext for CLI", () => {
    expect(localAuthContext("cli-user").source).toBe("local");
  });

  it("authContextFromOAuth uses openId as principal", () => {
    expect(authContextFromOAuth({ openId: "u1", scopes: ["a"] })).toEqual({
      principalId: "u1",
      source: "oauth",
      scopes: ["a"],
    });
  });
});
