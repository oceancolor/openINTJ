/**
 * P3-3 / P3-5 credential ring: secrets live in env or a path-configured file,
 * never embedded in OPENINTJ_MCP_SERVERS JSON.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

export const CREDENTIAL_RING_PATH_ENV = "OPENINTJ_CREDENTIAL_RING_PATH";
export const TENCENT_DOCS_RING_KEY = "tencent-docs";

export interface StoredOAuthTokens {
  accessToken: string;
  refreshToken?: string;
  openId?: string;
  expiresAt?: number;
  scopes?: string[];
}

type RingFile = Record<string, StoredOAuthTokens>;

const readRing = (path: string): RingFile => {
  if (!existsSync(path)) return {};
  try {
    const raw = readFileSync(path, "utf8");
    const parsed = JSON.parse(raw) as RingFile;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
};

/** File-backed credential ring. Path comes from env; contents are secrets. */
export class FileCredentialRing {
  constructor(private readonly path: string) {}

  get(provider: string): StoredOAuthTokens | undefined {
    const entry = readRing(this.path)[provider];
    if (!entry?.accessToken?.trim()) return undefined;
    return {
      accessToken: entry.accessToken.trim(),
      ...(entry.refreshToken?.trim() ? { refreshToken: entry.refreshToken.trim() } : {}),
      ...(entry.openId?.trim() ? { openId: entry.openId.trim() } : {}),
      ...(typeof entry.expiresAt === "number" ? { expiresAt: entry.expiresAt } : {}),
      ...(entry.scopes ? { scopes: entry.scopes } : {}),
    };
  }

  set(provider: string, tokens: StoredOAuthTokens): void {
    const next: RingFile = { ...readRing(this.path), [provider]: tokens };
    mkdirSync(dirname(this.path), { recursive: true });
    writeFileSync(this.path, `${JSON.stringify(next, null, 2)}\n`, { mode: 0o600 });
  }

  delete(provider: string): void {
    const ring = readRing(this.path);
    if (!(provider in ring)) return;
    delete ring[provider];
    mkdirSync(dirname(this.path), { recursive: true });
    writeFileSync(this.path, `${JSON.stringify(ring, null, 2)}\n`, { mode: 0o600 });
  }
}

export const openCredentialRingFromEnv = (
  env: NodeJS.ProcessEnv = process.env,
): FileCredentialRing | undefined => {
  const path = env[CREDENTIAL_RING_PATH_ENV]?.trim();
  return path ? new FileCredentialRing(path) : undefined;
};
