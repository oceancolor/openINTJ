/**
 * P2-4 / P3-4 G-field / G-activate: fail-closed auto-apply gate for shadow memory.
 * Default remains shadow_only; OPENINTJ_MEMORY_AUTO_APPLY never bypasses G-field.
 */

export const MEMORY_AUTO_APPLY_ENV = "OPENINTJ_MEMORY_AUTO_APPLY";
/** RFC-021 复盘双门：applied+dismissed ≥ 此阈值才允许考虑 auto-apply。 */
export const FIELD_REVIEW_THRESHOLD = 50;
/** RFC-021 复盘日（Asia/Shanghai 2026-12-02 00:00）；先到先开。 */
export const FIELD_DEADLINE_MS = Date.parse("2026-12-02T00:00:00+08:00");
export const FIELD_DEADLINE_ENV = "OPENINTJ_MEMORY_FIELD_DEADLINE_MS";

export interface ReviewTallies {
  shadowOnly: number;
  applied: number;
  dismissed: number;
  /** applied + dismissed */
  reviewed: number;
}

export interface FieldGateResult {
  passed: boolean;
  reason: string;
  tallies: ReviewTallies;
  threshold: number;
  /** Which arm opened the gate (if passed). */
  via?: "count" | "deadline";
  deadlineMs: number;
  nowMs: number;
}

export const emptyReviewTallies = (): ReviewTallies => ({
  shadowOnly: 0,
  applied: 0,
  dismissed: 0,
  reviewed: 0,
});

export const resolveFieldDeadlineMs = (env: NodeJS.ProcessEnv = process.env): number => {
  const raw = env[FIELD_DEADLINE_ENV]?.trim();
  if (raw) {
    const n = Number.parseInt(raw, 10);
    if (Number.isFinite(n) && n > 0) return n;
  }
  return FIELD_DEADLINE_MS;
};

export const evaluateFieldGate = (
  tallies: ReviewTallies,
  opts: {
    threshold?: number;
    nowMs?: number;
    deadlineMs?: number;
  } = {},
): FieldGateResult => {
  const threshold = opts.threshold ?? FIELD_REVIEW_THRESHOLD;
  const deadlineMs = opts.deadlineMs ?? FIELD_DEADLINE_MS;
  const nowMs = opts.nowMs ?? Date.now();
  const byCount = tallies.reviewed >= threshold;
  const byDate = nowMs >= deadlineMs;
  if (byCount) {
    return {
      passed: true,
      reason: `G-field met: reviewed=${tallies.reviewed} ≥ ${threshold}`,
      tallies,
      threshold,
      via: "count",
      deadlineMs,
      nowMs,
    };
  }
  if (byDate) {
    return {
      passed: true,
      reason: `G-field met: deadline reached (now=${nowMs} ≥ ${deadlineMs}); reviewed=${tallies.reviewed}`,
      tallies,
      threshold,
      via: "deadline",
      deadlineMs,
      nowMs,
    };
  }
  return {
    passed: false,
    reason: `G-field not met: reviewed=${tallies.reviewed} < ${threshold} and before deadline ${deadlineMs}`,
    tallies,
    threshold,
    deadlineMs,
    nowMs,
  };
};

/**
 * Auto-apply is on only when env is explicitly 1/true/whitelist AND G-field passed.
 * Whitelist: comma-separated memory kinds (`fact,preference`) or plural aliases (`facts,preferences`);
 * `1`/`true`/`all` = all kinds.
 */
export const resolveAutoApplyPolicy = (
  env: NodeJS.ProcessEnv = process.env,
): { enabled: boolean; whitelist: "all" | readonly string[] | null; raw: string | undefined } => {
  const raw = env[MEMORY_AUTO_APPLY_ENV]?.trim();
  if (!raw || raw === "0" || raw.toLowerCase() === "false") {
    return { enabled: false, whitelist: null, raw };
  }
  if (raw === "1" || raw.toLowerCase() === "true" || raw.toLowerCase() === "all") {
    return { enabled: true, whitelist: "all", raw };
  }
  const parts = raw
    .split(",")
    .map((s) => normalizeWhitelistToken(s.trim()))
    .filter((s) => s.length > 0);
  if (parts.length === 0) return { enabled: false, whitelist: null, raw };
  return { enabled: true, whitelist: parts, raw };
};

/** Map profile-ish plurals to MemoryCandidate.kind. */
export const normalizeWhitelistToken = (token: string): string => {
  const t = token.trim().toLowerCase();
  if (t === "preferences" || t === "preference") return "preference";
  if (t === "facts" || t === "fact") return "fact";
  if (t === "intentions" || t === "intention") return "intention";
  if (t === "episodes" || t === "episode") return "episode";
  if (t === "notes" || t === "note") return "note";
  if (t === "procedures" || t === "procedure") return "procedure";
  if (t === "state_references" || t === "state_reference") return "state_reference";
  return t;
};

export const isCandidateAutoApplicable = (
  candidate: { section?: string; kind?: string; key?: string },
  policy: ReturnType<typeof resolveAutoApplyPolicy>,
  field: FieldGateResult,
): boolean => {
  if (!policy.enabled || !field.passed || !policy.whitelist) return false;
  if (policy.whitelist === "all") return true;
  const kind = normalizeWhitelistToken(candidate.kind ?? candidate.section ?? "");
  if (!kind) return false;
  return policy.whitelist.includes(kind);
};

export interface AutoApplyAuditEntry {
  at: number;
  candidateId: string;
  decision: "applied" | "skipped" | "failed";
  reason: string;
  principalId: string;
  kind?: string;
}

export interface AutoApplyReport {
  field: FieldGateResult;
  policyEnabled: boolean;
  attempted: number;
  applied: number;
  skipped: number;
  failed: number;
  audit: AutoApplyAuditEntry[];
}
