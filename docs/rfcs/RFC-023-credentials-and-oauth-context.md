# RFC-023: Credential Ring + OAuth Auth Context

- **Status:** Accepted (Wave 1 draft; implementation in progress)
- **Date:** 2026-11-30
- **Extends:** RFC-020 (identity graph), RFC-022 (MCP HTTP tokenEnv), P2-2 API bearer
- **P3:** P3-3

## Motivation

P2-2 only gates `/api/*` with a shared secret. Enterprise connectors (Tencent Docs, remote MCP OAuth) need a **principal-aware** auth context and a **credential ring** that never writes refresh tokens to the workspace as plaintext JSON.

## Decision

1. Introduce `AuthContext`: `{ principalId, source, scopes?, expiresAt? }` resolved per request / CLI session.
2. Shared-secret bearer maps to a configured principal (`OPENINTJ_API_PRINCIPAL`, default `local-api`).
3. Credential ring v1: resolve secrets by **env var name** or OS keyring adapter interface; MCP/`tokenEnv` already follows this — generalize as `resolveCredential(ref)`.
4. OAuth v1: support authorization-code or device-code for **one** provider adapter (Tencent Docs first consumer in P3-5); store refresh token via credential ring, not in `OPENINTJ_MCP_SERVERS` JSON.
5. Thread `principalId` into memory review / grants (replace hard-coded `"cli-user"` where host has context).

## Non-goals (this RFC revision)

- Full IdP federation / SAML
- Multi-tenant cloud control plane
- Auto-scraping mailbox OAuth without user consent UI

## Evidence / landing

- `AuthContext` types + `resolveAuthContextFromBearer`
- Server `apiAuthMiddleware` attaches context when token present
- Unit tests for principal mapping
- Live OAuth provider = P3-5 / RFC-024（腾讯文档授权码 + 凭据环）✅

## Open write trigger

Wave 1 start (met). Provider-specific OAuth endpoints documented when P3-5 begins.
