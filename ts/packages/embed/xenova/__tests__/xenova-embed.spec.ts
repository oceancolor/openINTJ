import { describe, expect, it, vi } from "vitest";

const { fakePipe } = vi.hoisted(() => ({
  fakePipe: vi.fn(async (text: string, _opts?: unknown) => {
    // fake 384 维输出，基于 char codes 简单生成
    const data = new Array(384).fill(0).map((_, i) => Math.sin(i * 0.1 + text.charCodeAt(0)) * 0.1);
    return { data, dims: [1, 384] };
  }),
}));

vi.mock("@xenova/transformers", () => ({
  pipeline: vi.fn(async () => fakePipe),
}));

import { XenovaEmbedder, loadXenovaEmbedderConfigFromEnv } from "../src/index.js";

describe("XenovaEmbedder", () => {
  it("loads pipeline and returns 384-dim embedding", async () => {
    const e = new XenovaEmbedder();
    const v = await e.embed("hello world");
    expect(v).toHaveLength(384);
    expect(e.dimension).toBe(384);
    expect(e.name).toBe("xenova:Xenova/all-MiniLM-L6-v2");
  });

  it("embedBatch returns matrix of shape [N, 384]", async () => {
    const e = new XenovaEmbedder();
    const out = await e.embedBatch(["a", "b", "c"]);
    expect(out).toHaveLength(3);
    for (const row of out) expect(row).toHaveLength(384);
  });

  it("warmup pre-loads the pipeline", async () => {
    const e = new XenovaEmbedder();
    await expect(e.warmup()).resolves.toBeUndefined();
  });

  it("encodes multilingual E5 queries and stored passages with their respective prefixes", async () => {
    const e = new XenovaEmbedder({ model: "Xenova/multilingual-e5-small" });
    const options = { pooling: "mean", normalize: true };
    await e.embedQuery("测试");
    await e.embed("条目");
    await e.embedBatch(["第一条", "第二条"]);

    expect(fakePipe).toHaveBeenCalledWith("query: 测试", options);
    expect(fakePipe).toHaveBeenCalledWith("passage: 条目", options);
    expect(fakePipe).toHaveBeenCalledWith("passage: 第一条", options);
    expect(fakePipe).toHaveBeenCalledWith("passage: 第二条", options);
  });

  it.each(["Xenova/all-MiniLM-L6-v2", "Xenova/multilingual-e5-large-instruct"])(
    "preserves search input for %s",
    async (model) => {
      const e = new XenovaEmbedder({ model });
      await e.embedQuery("用户提供的查询");
      expect(fakePipe).toHaveBeenLastCalledWith("用户提供的查询", {
        pooling: "mean",
        normalize: true,
      });
    },
  );

  it("loadFromEnv parses config", () => {
    const cfg = loadXenovaEmbedderConfigFromEnv({
      XENOVA_MODEL: "Xenova/bge-small-en-v1.5",
      XENOVA_POOLING: "cls",
      XENOVA_NORMALIZE: "false",
      XENOVA_CACHE_DIR: "C:/tmp/cache",
    });
    expect(cfg.model).toBe("Xenova/bge-small-en-v1.5");
    expect(cfg.pooling).toBe("cls");
    expect(cfg.normalize).toBe(false);
    expect(cfg.cacheDir).toBe("C:/tmp/cache");
  });
});
