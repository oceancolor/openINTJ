# RFC-022: MCP HTTP/SSE Transport + Credential-from-Env

- **Status:** Accepted (minimal)
- **Date:** 2026-11-30
- **Reverses:** RFC-016 non-goal「不做 HTTP/SSE」for outbound MCP clients only

## Motivation

P2-5 requires talking to remote MCP servers (and later Tencent Docs-style HTTP APIs) without spawning stdio children. Credentials must stay in process env / OS keyring — never in `OPENINTJ_MCP_SERVERS` JSON plaintext beyond a `tokenEnv` *name*.

## Decision

1. Add `createHttpSseTransport({ url, headers?, fetchImpl? })` implementing `McpTransport`.
2. Extend `McpServerConfig` with `url` + optional `tokenEnv` / `headers`. When `url` is set, HTTP wins over `command`.
3. Bearer is resolved at connector build time via `process.env[tokenEnv]` → `Authorization` header.
4. OAuth device-flow / OS keyring remain out of scope for this RFC revision (phase 2).

## Non-goals

- Hosting an inbound MCP HTTP server inside OpenINTJ
- Persisting refresh tokens to disk
- Full MCP Streamable HTTP session resumability

## Evidence

- `ts/packages/connectors/src/mcp/http-sse-transport.ts`
- `connectorsFromEnv` accepts `{ id, url, tokenEnv }`
- Unit tests with mocked `fetch`
