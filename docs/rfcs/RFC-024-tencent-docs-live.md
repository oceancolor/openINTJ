# RFC-024: Tencent Docs Live Connector + OAuth

- **Status:** Accepted (Wave 2 / P3-5)
- **Date:** 2026-11-30
- **Extends:** RFC-016 (connectors), RFC-017 (evidence), RFC-022 (tokenEnv), RFC-023 (credential ring / AuthContext)
- **P3:** P3-5

## Motivation

P2-7 shipped a fail-closed skeleton that used a single Bearer token against a placeholder `/openapi/v1` base. Real Tencent Docs OpenAPI requires OAuth 2.0 authorization-code flow and a three-header session (`Access-Token`, `Client-Id`, `Open-Id`). Refresh tokens must not live inside `OPENINTJ_MCP_SERVERS` JSON.

## Decision

1. **OAuth provider (authorization-code):** `createTencentDocsOAuthProvider` builds authorize URLs, exchanges `code` → tokens, and refreshes via `grant_type=refresh_token` against `docs.qq.com/oauth/v2/*`.
2. **Credential ring:** `OPENINTJ_CREDENTIAL_RING_PATH` points at a mode-0600 JSON file holding provider tokens (`tencent-docs`). Client secret stays in `OPENINTJ_TENCENT_DOCS_CLIENT_SECRET` env only.
3. **Live tools:** `tencent_docs_list` → `GET /openapi/drive/v2/folders/{folderId}`; `tencent_docs_get` → `GET /openapi/drive/v2/files/{fileId}/metadata`. Both fail-closed on HTTP/`ret!=0`; success payloads include `contentHash` + `source: "live"` for ToolHub evidence.
4. **Session resolution:** env trio (`OPENINTJ_TENCENT_DOCS_TOKEN` + `CLIENT_ID` + `OPEN_ID`) **or** ring tokens + `CLIENT_ID`. Incomplete session → connector not registered / tools empty.
5. **AuthContext:** OAuth openId maps to `source: "oauth"` via `authContextFromOAuth` / connector status.

## Non-goals

- Full document body export / write APIs (writable connectors remain RFC-017 opt-in)
- Device-code flow (Tencent Docs documents authorization-code only)
- Hosting a public OAuth callback UI in Desktop (CLI/server exchange helpers first)

## Env reference

| Var | Role |
|---|---|
| `OPENINTJ_TENCENT_DOCS_CLIENT_ID` | App client id (header + OAuth) |
| `OPENINTJ_TENCENT_DOCS_CLIENT_SECRET` | OAuth token exchange only |
| `OPENINTJ_TENCENT_DOCS_REDIRECT_URI` | Registered redirect |
| `OPENINTJ_TENCENT_DOCS_TOKEN` | Access token (optional if ring has it) |
| `OPENINTJ_TENCENT_DOCS_OPEN_ID` | Open-Id / user_id |
| `OPENINTJ_TENCENT_DOCS_BASE_URL` | Default `https://docs.qq.com` |
| `OPENINTJ_CREDENTIAL_RING_PATH` | File credential ring |

## Evidence / landing

- `ts/packages/connectors/src/oauth/tencent-docs-oauth.ts`
- `ts/packages/connectors/src/tencent-docs.ts` (live list/get)
- `ts/packages/shared/src/credential-ring.ts`
- Unit tests with mocked OpenAPI / OAuth (`tencent-docs-live.spec.ts`)

## Live gate

Real network verification: set env trio (or ring) and call tools outside CI; CI remains mock-only.
