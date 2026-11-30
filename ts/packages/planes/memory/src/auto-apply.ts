import type { CandidateOutcomeRecord } from "./canonical.js";
import {
  type AutoApplyAuditEntry,
  type AutoApplyReport,
  emptyReviewTallies,
  evaluateFieldGate,
  isCandidateAutoApplicable,
  resolveAutoApplyPolicy,
  resolveFieldDeadlineMs,
} from "./activation-gate.js";

export const AUTO_APPLY_PRINCIPAL = "auto-apply";

const talliesFromOutcomes = (outcomes: readonly CandidateOutcomeRecord[]) => {
  const tallies = emptyReviewTallies();
  for (const o of outcomes) {
    if (o.status === "shadow_only") tallies.shadowOnly += 1;
    else if (o.status === "applied") tallies.applied += 1;
    else if (o.status === "dismissed") tallies.dismissed += 1;
  }
  tallies.reviewed = tallies.applied + tallies.dismissed;
  return tallies;
};

const parseKind = (candidateJson: string): string | undefined => {
  try {
    const raw = JSON.parse(candidateJson) as { kind?: unknown };
    return typeof raw.kind === "string" ? raw.kind : undefined;
  } catch {
    return undefined;
  }
};

/**
 * P3-4: fail-closed auto-apply pass over shadow_only candidates.
 * Never applies when env unset or G-field closed; whitelist filters by kind.
 */
export const runAutoApplyPass = async (opts: {
  outcomes: readonly CandidateOutcomeRecord[];
  apply: (
    candidateId: string,
    principalId: string,
  ) => Promise<{ candidateId: string; status: "applied" | "dismissed"; fragmentId?: string }>;
  /** Limit to these ids (e.g. just-recorded batch); default = all shadow_only. */
  candidateIds?: readonly string[];
  principalId?: string;
  env?: NodeJS.ProcessEnv;
  nowMs?: number;
  onAudit?: (entry: AutoApplyAuditEntry) => void;
}): Promise<AutoApplyReport> => {
  const env = opts.env ?? process.env;
  const principalId = opts.principalId ?? AUTO_APPLY_PRINCIPAL;
  const nowMs = opts.nowMs ?? Date.now();
  const policy = resolveAutoApplyPolicy(env);
  const tallies = talliesFromOutcomes(opts.outcomes);
  const field = evaluateFieldGate(tallies, {
    nowMs,
    deadlineMs: resolveFieldDeadlineMs(env),
  });

  const audit: AutoApplyAuditEntry[] = [];
  const push = (entry: AutoApplyAuditEntry) => {
    audit.push(entry);
    opts.onAudit?.(entry);
  };

  if (!policy.enabled) {
    return {
      field,
      policyEnabled: false,
      attempted: 0,
      applied: 0,
      skipped: 0,
      failed: 0,
      audit: [
        {
          at: nowMs,
          candidateId: "*",
          decision: "skipped",
          reason: "OPENINTJ_MEMORY_AUTO_APPLY unset/off — stay shadow_only",
          principalId,
        },
      ],
    };
  }

  if (!field.passed) {
    return {
      field,
      policyEnabled: true,
      attempted: 0,
      applied: 0,
      skipped: 0,
      failed: 0,
      audit: [
        {
          at: nowMs,
          candidateId: "*",
          decision: "skipped",
          reason: field.reason,
          principalId,
        },
      ],
    };
  }

  const idFilter = opts.candidateIds ? new Set(opts.candidateIds) : undefined;
  const pending = opts.outcomes.filter(
    (o) =>
      o.status === "shadow_only" &&
      (!idFilter || idFilter.has(o.candidateId)),
  );

  let applied = 0;
  let skipped = 0;
  let failed = 0;
  for (const outcome of pending) {
    const kind = parseKind(outcome.candidateJson);
    const candidateRef = kind ? { kind } : {};
    if (!isCandidateAutoApplicable(candidateRef, policy, field)) {
      skipped += 1;
      push({
        at: nowMs,
        candidateId: outcome.candidateId,
        decision: "skipped",
        reason: `kind=${kind ?? "?"} not in whitelist`,
        principalId,
        ...(kind ? { kind } : {}),
      });
      continue;
    }
    try {
      const out = await opts.apply(outcome.candidateId, principalId);
      if (out.status === "applied") {
        applied += 1;
        push({
          at: nowMs,
          candidateId: outcome.candidateId,
          decision: "applied",
          reason: `auto-apply via G-field(${field.via})`,
          principalId,
          ...(kind ? { kind } : {}),
        });
      } else {
        skipped += 1;
        push({
          at: nowMs,
          candidateId: outcome.candidateId,
          decision: "skipped",
          reason: `apply returned ${out.status}`,
          principalId,
          ...(kind ? { kind } : {}),
        });
      }
    } catch (error) {
      failed += 1;
      push({
        at: nowMs,
        candidateId: outcome.candidateId,
        decision: "failed",
        reason: error instanceof Error ? error.message : String(error),
        principalId,
        ...(kind ? { kind } : {}),
      });
    }
  }

  return {
    field,
    policyEnabled: true,
    attempted: pending.length,
    applied,
    skipped,
    failed,
    audit,
  };
};
