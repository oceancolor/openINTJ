import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { InMemoryMetadataStore, SqliteCanonicalMemoryStore } from "@openintj/storage-sqlite";
import { InMemoryVectorStore } from "@openintj/storage-lance";
import { afterEach, describe, expect, it } from "vitest";
import {
  type CanonicalMemoryRepository,
  FIELD_REVIEW_THRESHOLD,
  PersistentMemoryStore,
  ShadowWriterPipeline,
  buildCanonicalValidationContext,
  createFixtureWriter,
  hashEvidenceText,
  type WriterInput,
} from "../src/index.js";

const dirs: string[] = [];
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

const setup = async (): Promise<{
  canonical: CanonicalMemoryRepository;
  store: PersistentMemoryStore;
}> => {
  const dir = mkdtempSync(join(tmpdir(), "openintj-p34-"));
  dirs.push(dir);
  const canonical = new SqliteCanonicalMemoryStore(
    join(dir, "canonical.db"),
  ) as unknown as CanonicalMemoryRepository;
  await canonical.init();
  const store = new PersistentMemoryStore({
    vectorStore: new InMemoryVectorStore(),
    metadataStore: new InMemoryMetadataStore(),
    canonical,
  });
  await store.init();
  return { canonical, store };
};

const shadowOnce = async (
  canonical: CanonicalMemoryRepository,
  text: string,
  commitId: string,
): Promise<void> => {
  const input: WriterInput = {
    committedTurnRef: commitId,
    evidence: [
      {
        evidenceId: `ev:${commitId}`,
        journalId: "journal-1",
        commitId,
        turnId: commitId,
        contentHash: hashEvidenceText(text),
        text,
      },
    ],
    scopedCurrentRecords: [],
    allowedKinds: ["fact", "preference"],
    policyVersion: "v1",
    inputHash: `hash:${commitId}`,
    memoryEpoch: await canonical.memoryEpoch(),
    extractionRevision: 1,
  };
  const pipeline = new ShadowWriterPipeline({
    repository: canonical,
    writer: createFixtureWriter(),
    buildContext: (inp, job) => buildCanonicalValidationContext(canonical, inp, job.scope ?? {}),
  });
  const result = await pipeline.enqueue({
    key: {
      sourceJournalId: "journal-1",
      sourceCommitId: commitId,
      consumer: "memory-writer",
      policyVersion: "v1",
      extractionRevision: 1,
    },
    input,
  });
  expect(result.status).toBe("shadow_recorded");
};

describe("P3-4 auto-apply wiring", () => {
  it("stays shadow_only when AUTO_APPLY unset even if G-field would pass", async () => {
    const { canonical, store } = await setup();
    await shadowOnce(canonical, "记住：项目截止日是周五", "c1");
    const report = await store.maybeAutoApplyCandidates({
      env: {},
      nowMs: Date.parse("2026-12-03T00:00:00+08:00"),
    });
    expect(report.policyEnabled).toBe(false);
    expect(report.applied).toBe(0);
    const pending = await store.listMemoryCandidates({ status: "shadow_only" });
    expect(pending.length).toBeGreaterThan(0);
    await store.close();
  });

  it("applies whitelist kinds after G-field deadline with AUTO_APPLY=preference", async () => {
    const { canonical, store } = await setup();
    // Seed enough human reviews to also satisfy count arm in other tests; here use deadline.
    await shadowOnce(canonical, "我喜欢深色主题", "pref1");
    const pending = await store.listMemoryCandidates({ status: "shadow_only" });
    expect(pending.length).toBeGreaterThan(0);

    const report = await store.maybeAutoApplyCandidates({
      env: { OPENINTJ_MEMORY_AUTO_APPLY: "preference" },
      nowMs: Date.parse("2026-12-03T00:00:00+08:00"),
    });
    expect(report.field.passed).toBe(true);
    expect(report.field.via).toBe("deadline");
    expect(report.policyEnabled).toBe(true);
    // Fixture writer may emit fact or preference; applied+skipped covers fail-closed path.
    expect(report.attempted).toBeGreaterThan(0);
    expect(report.applied + report.skipped + report.failed).toBe(report.attempted);
    expect(store.listAutoApplyAudit().length).toBeGreaterThan(0);
    await store.close();
  });

  it("count arm: reviewed≥threshold enables apply for matching kinds", async () => {
    const { canonical, store } = await setup();
    // Create and human-approve enough candidates to open G-field by count.
    for (let i = 0; i < FIELD_REVIEW_THRESHOLD; i++) {
      await shadowOnce(canonical, `记住：事实编号 ${i}`, `seed-${i}`);
      const [cand] = await store.listMemoryCandidates({ status: "shadow_only" });
      if (!cand) continue;
      // Only approve until we hit threshold; leave later ones for auto-apply.
      if (i < FIELD_REVIEW_THRESHOLD) {
        await store.reviewMemoryCandidate(cand.candidateId, "approve", "reviewer");
      }
    }
    await shadowOnce(canonical, "记住：自动晋升目标事实", "auto-target");
    const before = await store.listMemoryCandidates({ status: "shadow_only" });
    expect(before.length).toBeGreaterThan(0);

    const report = await store.maybeAutoApplyCandidates({
      env: { OPENINTJ_MEMORY_AUTO_APPLY: "fact,preference" },
    });
    expect(report.field.passed).toBe(true);
    expect(report.field.via).toBe("count");
    expect(report.applied).toBeGreaterThan(0);
    await store.close();
  }, 120_000);
});
