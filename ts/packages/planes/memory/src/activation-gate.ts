/**
 * P2-4 G-field / G-activate: fail-closed auto-apply gate for shadow memory.
 * Default remains shadow_only; OPENINTJ_MEMORY_AUTO_APPLY never bypasses G-field.
 */

export const MEMORY_AUTO_APPLY_ENV = "OPENINTJ_MEMORY_AUTO_APPLY";
/** RFC-021 复盘双门：applied+dismissed ≥ 此阈值才允许考虑 auto-apply。 */
export const FIELD_REVIEW_THRESHOLD = 50;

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
}

export const emptyReviewTallies = (): ReviewTallies => ({
  shadowOnly: 0,
  applied: 0,
  dismissed: 0,
  reviewed: 0,
});

export const evaluateFieldGate = (
  tallies: ReviewTallies,
  threshold: number = FIELD_REVIEW_THRESHOLD,
): FieldGateResult => {
  const passed = tallies.reviewed >= threshold;
  return {
    passed,
    reason: passed
      ? `G-field met: reviewed=${tallies.reviewed} ≥ ${threshold}`
      : `G-field not met: reviewed=${tallies.reviewed} < ${threshold}`,
    tallies,
    threshold,
  };
};

/**
 * Auto-apply is on only when env is explicitly 1/true/whitelist AND G-field passed.
 * Whitelist string form: comma-separated section keys (e.g. `preferences,facts`); `1`/`true` = all.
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
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  if (parts.length === 0) return { enabled: false, whitelist: null, raw };
  return { enabled: true, whitelist: parts, raw };
};

export const isCandidateAutoApplicable = (
  candidate: { section?: string; key?: string },
  policy: ReturnType<typeof resolveAutoApplyPolicy>,
  field: FieldGateResult,
): boolean => {
  if (!policy.enabled || !field.passed || !policy.whitelist) return false;
  if (policy.whitelist === "all") return true;
  const section = candidate.section?.trim();
  if (!section) return false;
  return policy.whitelist.includes(section);
};
