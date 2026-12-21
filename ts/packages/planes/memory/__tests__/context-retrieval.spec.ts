import { type EmbeddingProvider, HookBus, TaskType, cosineSimilarity } from "@openintj/core";
import { describe, expect, it, vi } from "vitest";
import { ContextEngine, MemoryStore, hybridContextCandidates } from "../src/index.js";

const request = {
  query: "怎么判断一次数据库迁移是否成功？",
  history: [],
  taskType: TaskType.ANALYSIS,
  systemPrompt: "base",
  topK: 6,
};

const semanticProvider = (vector: number[]): EmbeddingProvider => ({
  name: "test-semantic",
  dimension: 2,
  embed: vi.fn(() => [0, 1]),
  embedQuery: vi.fn(async () => vector),
  embedBatch: vi.fn(() => []),
});

const direction = (cosine: number) => [cosine, Math.sqrt(1 - cosine ** 2)];
const e5Store = () =>
  new MemoryStore(
    {},
    {
      embedder: { ...semanticProvider([1, 0]), name: "xenova:Xenova/multilingual-e5-small" },
    },
  );

describe.each(["default", "hybrid"])("adaptive E5 evidence (%s)", (mode) => {
  // Intentionally rank by importance: the strongest semantic match can be
  // anywhere in the fused list, including below the requested topK.
  const makeEngine = (store: MemoryStore, minSemanticSimilarity?: number) => {
    const hybrid = hybridContextCandidates(store, {
      search(_query, vector, { filter, topK }) {
        return store.all
          .map((fragment) => ({
            doc: { id: fragment.fragmentId },
            score: fragment.importance,
            components: { vector: cosineSimilarity(vector, fragment.embedding), bm25: 0 },
          }))
          .sort((a, b) => b.score - a.score)
          .filter(filter)
          .slice(0, topK);
      },
    });
    return new ContextEngine({
      store,
      clock: () => 100,
      ...(mode === "hybrid" ? { candidateRetrieve: hybrid } : {}),
      ...(minSemanticSimilarity !== undefined ? { minSemanticSimilarity } : {}),
    });
  };

  it("uses the raw lead among eligible candidates before topK and preserves manual thresholds", async () => {
    const store = e5Store();
    const answer = store.addLongTerm("切换后比对两侧记录总数", {
      embedding: direction(0.864),
      importance: 0.2,
      validUntil: 110,
      assertion: "user",
    });
    store.addLongTerm("每周三有例会", {
      embedding: direction(0.84),
      importance: 1,
      assertion: "user",
    });
    const decoy = { embedding: direction(0.863), assertion: "user" } as const;
    store.addLongTerm("已过期", { ...decoy, validUntil: 1 });
    store.addLongTerm("其他工作区", { ...decoy, taskTags: ["workspace:other"] });
    store.addLongTerm("助手推断", { ...decoy, assertion: "inferred" });
    const input = { ...request, topK: 1, scope: { workspaceId: "mine" } };
    for (const threshold of [undefined, 0.87]) {
      const selected = await makeEngine(store, threshold).selectMemories(
        input,
        (fragment) => fragment.assertion === "user",
      );
      expect(selected.map(({ fragment }) => fragment)).toEqual(threshold ? [] : [answer]);
    }
  });

  it("does not invent confidence from a singleton, near ties, or low absolute scores", async () => {
    const store = e5Store();
    const engine = makeEngine(store);
    const first = store.addLongTerm("明晚跑步", { embedding: direction(0.864) });
    expect(await engine.selectMemories(request)).toEqual([]);
    const other = store.addLongTerm("周末聚餐", { embedding: direction(0.862) });
    expect(await engine.selectMemories(request)).toEqual([]);
    store.remove(first.fragmentId);
    store.remove(other.fragmentId);
    store.addLongTerm("明晚跑步", { embedding: direction(0.84) });
    store.addLongTerm("周末聚餐", { embedding: direction(0.4) });
    expect(await engine.selectMemories(request)).toEqual([]);
  });

  it("downweights an isolated runner-up but keeps lexical and exact identifier matches", async () => {
    const store = e5Store();
    store.addLongTerm("切换后比对记录总数", { embedding: direction(0.92) });
    store.addLongTerm("每周三有例会", { embedding: direction(0.875) });
    store.addLongTerm("数据库迁移指南", { embedding: direction(0.79) });
    const engine = makeEngine(store);
    const selected = await engine.selectMemories(request);
    expect(selected.map(({ fragment }) => fragment.content).sort()).toEqual(
      ["切换后比对记录总数", "数据库迁移指南"].sort(),
    );
    store.addLongTerm("版本 v1.2.4", { embedding: direction(0.98) });
    store.addLongTerm("版本 v1.2.3", { embedding: direction(0.6) });
    const exact = await engine.selectMemories({ ...request, query: "v1.2.3" });
    expect(exact.map(({ fragment }) => fragment.content)).toEqual(["版本 v1.2.3"]);
  });
});

describe("memory evidence for model prompts", () => {
  it("can abstain even with high importance, tag boosts and a perfect SHA vector match", async () => {
    const hooks = new HookBus();
    const injected = vi.fn();
    hooks.on("event.MEMORY_INJECTED", injected);
    const store = new MemoryStore();
    for (const text of [
      "周四晚上去游泳",
      "烤箱最高温度是二百二十度",
      "蓝莓蛋糕用低筋面粉",
      "旅行偏好靠窗的座位",
      "盆栽冬季每周浇水一次",
      "餐厅预订在七点",
    ]) {
      store.addLongTerm(text, {
        taskTags: [request.taskType],
        importance: 1,
        embedding: await store.embedder.embed(request.query),
      });
    }
    const engine = new ContextEngine({ store, hooks });
    const result = await engine.build({ ...request, usageEventId: "empty" });
    expect(result.memoryFragments).toEqual([]);
    expect(result.systemPrompt).toBe("base");
    expect(injected).not.toHaveBeenCalled();
    expect(store.all.every((f) => f.accessCount === 0)).toBe(true);
    expect(engine.retriever.retrieve(request.query)).toHaveLength(6);
    // A later task in the same run can still use memory exactly once.
    const next = { ...request, query: "游泳", usageEventId: "empty" };
    await engine.build(next);
    await engine.build(next);
    expect(injected).toHaveBeenCalledTimes(1);
    expect(store.all.find((f) => f.content.includes("游泳"))?.accessCount).toBe(1);
  });

  it("admits a paraphrase by raw query cosine and keeps the cap as an upper bound", async () => {
    const embedder = semanticProvider([1, 0]);
    const store = new MemoryStore({}, { embedder });
    const relevant = store.addLongTerm("切换后比对两侧记录总数", { embedding: [1, 0] });
    store.addLongTerm("每周三有例会", { embedding: [0.1, 1] });
    const engine = new ContextEngine({ store });
    const result = await engine.build({ ...request, usageEventId: "paraphrase" });
    expect(embedder.embedQuery).toHaveBeenCalledWith(request.query);
    expect(embedder.embed).not.toHaveBeenCalled();
    expect(result.memoryFragments.map((f) => f.fragmentId)).toEqual([relevant.fragmentId]);
    expect(relevant.accessCount).toBe(1);
  });

  it("reuses only the query vector across planning and execution in one run", async () => {
    const embedder = semanticProvider([1, 0]);
    const store = new MemoryStore({}, { embedder });
    const fragment = store.addLongTerm("切换后比对两侧记录总数", { embedding: [1, 0] });
    const engine = new ContextEngine({ store });
    const run = { ...request, scope: { workspaceId: "mine" } };
    expect(await engine.selectMemories(run)).toHaveLength(1);
    expect(fragment.accessCount).toBe(0);
    store.remove(fragment.fragmentId);
    store.addLongTerm("明天去游泳", { embedding: [0, 1] });
    expect((await engine.build(run)).memoryFragments).toEqual([]);
    expect(embedder.embedQuery).toHaveBeenCalledTimes(1);
    await engine.selectMemories({ ...run, query: "下次开会时间" });
    await engine.selectMemories({ ...run, scope: { ...run.scope } });
    expect(embedder.embedQuery).toHaveBeenCalledTimes(3);
  });

  it("degrades to scoped lexical lookup on a provider failure, before the topK cutoff", async () => {
    const embedder = semanticProvider([]);
    embedder.embedQuery = vi.fn().mockRejectedValue(new Error("offline"));
    const store = new MemoryStore({}, { embedder });
    store.addLongTerm(request.query, { taskTags: ["workspace:other"] });
    store.addLongTerm(request.query, { validUntil: 1 });
    store.addLongTerm("猫喜欢晒太阳", { importance: 1 });
    store.addLongTerm("数据库校验时比对记录总数", { taskTags: ["workspace:mine"] });
    const engine = new ContextEngine({ store });
    const run = { ...request, scope: { workspaceId: "mine" }, topK: 1 };
    await engine.selectMemories(run);
    const result = await engine.build(run);
    expect(result.memoryFragments.map((f) => f.content)).toEqual(["数据库校验时比对记录总数"]);
    await engine.build({ ...request, topK: 0 });
    await engine.build({ ...request, query: "  " });
    expect(embedder.embedQuery).toHaveBeenCalledTimes(1);
    await engine.build({ ...run, scope: { ...run.scope } });
    expect(embedder.embedQuery).toHaveBeenCalledTimes(2);
  });

  it.each([
    ["12.9", "12.5", "１２.５"],
    ["v1.2.4", "v1.2.3", "v1.2.3"],
    ["-12.5", "+12.5", "+12.5"],
    ["18080", "8080", "8080"],
  ])("does not confuse %s with %s", async (other, target, query) => {
    const store = new MemoryStore({}, { embedder: semanticProvider([0, 1]) });
    store.addLongTerm(other);
    store.addLongTerm(target);
    const result = await new ContextEngine({ store }).build({ ...request, query });
    expect(result.memoryFragments.map((f) => f.content)).toEqual([target]);
  });
});
