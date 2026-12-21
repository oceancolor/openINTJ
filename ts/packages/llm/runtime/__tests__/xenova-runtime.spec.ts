import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { writeEmbeddingFingerprint } from "../src/embedding-fingerprint.js";
import {
  prepareEmbedder,
  validateEmbeddingFingerprintForDataDir,
} from "../src/embedding-persistence.js";
import { resolveModelRuntime } from "../src/index.js";
import { resolveEmbedder } from "../src/resolve-embedder.js";

const { fakePipe, fakePipeline } = vi.hoisted(() => {
  const fakePipe = vi.fn(async (_text: string, _opts: unknown) => ({
    data: new Float32Array(384),
    dims: [1, 384],
  }));
  return {
    fakePipe,
    fakePipeline: vi.fn(async (_task: string, _model: string, _opts: unknown) => fakePipe),
  };
});

vi.mock("@openintj/embed-xenova", () => import("../../../embed/xenova/src/index.js"));
vi.mock("@xenova/transformers", () => ({ pipeline: fakePipeline }));

const legacyFingerprint = {
  schemaVersion: 1 as const,
  provider: "xenova:Xenova/all-MiniLM-L6-v2",
  model: "xenova",
  dimension: 384,
};

describe("Xenova runtime", () => {
  it("applies environment configuration and reports the configured model", async () => {
    const resolved = await resolveEmbedder({
      env: {
        EMBED_PROVIDER: "xenova",
        XENOVA_MODEL: "Xenova/multilingual-e5-small",
        XENOVA_POOLING: "cls",
        XENOVA_NORMALIZE: "false",
        XENOVA_CACHE_DIR: "configured-cache",
      },
    });
    expect(resolved.status).toMatchObject({
      requestedProvider: "xenova",
      model: "Xenova/multilingual-e5-small",
      dimension: 384,
      status: "connected",
    });
    expect(fakePipeline).toHaveBeenLastCalledWith(
      "feature-extraction",
      "Xenova/multilingual-e5-small",
      { cache_dir: "configured-cache" },
    );
    expect(fakePipe).toHaveBeenLastCalledWith("passage: warmup", {
      pooling: "cls",
      normalize: false,
    });
  });

  it("reopens a default MiniLM store with its original fingerprint", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "openintj-xenova-"));
    try {
      await writeEmbeddingFingerprint(dataDir, legacyFingerprint);
      const opts = { embedProvider: "xenova", env: { XENOVA_CACHE_DIR: "minilm-cache" } } as const;
      const prepared = await prepareEmbedder(opts);
      const runtime = await resolveModelRuntime({ provider: "mock", ...opts });
      expect(runtime.status.embed.model).toBe("Xenova/all-MiniLM-L6-v2");
      expect(runtime.embeddingFingerprint).toEqual(legacyFingerprint);
      expect(prepared.fingerprint).toEqual(legacyFingerprint);
      await validateEmbeddingFingerprintForDataDir(dataDir, prepared.fingerprint, 1);
    } finally {
      await rm(dataDir, { recursive: true, force: true });
    }
  });

  it("rejects a same-dimension vector transform when opening a legacy store", async () => {
    const dataDir = await mkdtemp(join(tmpdir(), "openintj-xenova-"));
    try {
      await writeEmbeddingFingerprint(dataDir, legacyFingerprint);
      const prepared = await prepareEmbedder({
        embedProvider: "xenova",
        env: { XENOVA_POOLING: "cls" },
      });
      expect(prepared.fingerprint.dimension).toBe(legacyFingerprint.dimension);
      await expect(
        validateEmbeddingFingerprintForDataDir(dataDir, prepared.fingerprint, 1),
      ).rejects.toMatchObject({ code: "EMBEDDING_FINGERPRINT_MISMATCH" });
    } finally {
      await rm(dataDir, { recursive: true, force: true });
    }
  });
});
