import { MockLlmClient } from "@openintj/model-runtime";
import { afterEach, describe, expect, it, vi } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";

afterEach(() => vi.unstubAllEnvs());

it.runIf(process.env["RUN_E5_RECALL"] === "1")(
  "shares the E5 memory query between explicit planning and execution",
  async () => {
    vi.stubEnv("XENOVA_MODEL", "Xenova/multilingual-e5-small");
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "xenova",
      persistenceMode: "memory",
      enableTaskPool: false,
      inputStructuring: "off",
    });
    try {
      const store = agent.persistentStore;
      const query = "请规划数据库迁移的交付物与验收节点";
      const note = "数据库迁移需要逐表比对行数";
      await store.addLongTermAsync(note, { assertion: "user" });
      const embed = vi.spyOn(store.embedder, "embedQuery");
      const llm = new MockLlmClient();
      const chat = vi
        .spyOn(llm, "chat")
        .mockResolvedValueOnce(
          JSON.stringify({
            goal: "迁移数据库",
            steps: [{ title: "确认时间" }, { title: "比对行数" }],
          }),
        )
        .mockResolvedValue("FINAL: 1. 确认时间。2. 比对行数。");
      await agent.run(query, { llm });
      expect(JSON.stringify(chat.mock.calls[0]?.[0])).toContain(note);
      expect(JSON.stringify(chat.mock.calls.slice(1))).toContain(note);
      expect(embed.mock.calls.filter(([text]) => text === query)).toHaveLength(1);
    } finally {
      await agent.close();
    }
  },
  180_000,
);

describe.each(["0", "1"])("desktop planning with OPENINTJ_LOOP_HYBRID=%s", (mode) => {
  it("uses current user evidence before planning, scoped to the active workspace", async () => {
    vi.stubEnv("OPENINTJ_LOOP_HYBRID", mode);
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      enableTaskPool: false,
      inputStructuring: "off",
    });
    try {
      const store = agent.persistentStore;
      const local = { assertion: "user", taskTags: ["workspace:mine"] } as const;
      await store.addLongTermAsync("数据库迁移需要逐表比对行数", local);
      await store.addLongTermAsync("明晚去游泳", local);
      await store.addLongTermAsync("数据库迁移旧规定", { ...local, validUntil: 1 });
      await store.addLongTermAsync("数据库迁移仅供其他工作区", {
        ...local,
        taskTags: ["workspace:other"],
      });
      await store.addLongTermAsync("数据库迁移助手猜测", {
        taskTags: ["workspace:mine", "user_input"],
        assertion: "inferred",
      });
      await agent.memory.recordUserInputAsync("数据库迁移安排在周三", ["workspace:mine"]);
      const llm = new MockLlmClient();
      const chat = vi
        .spyOn(llm, "chat")
        .mockResolvedValueOnce(
          JSON.stringify({
            goal: "迁移数据库",
            steps: [{ title: "确认时间" }, { title: "比对行数", dependencies: [1] }],
          }),
        )
        .mockResolvedValue("FINAL: 1. 确认迁移时间。2. 比对行数。");
      const result = await agent.run("请规划数据库迁移的交付物与验收节点", {
        contextTags: ["workspace:mine"],
        llm,
      });
      const firstRequest = JSON.stringify(chat.mock.calls[0]?.[0]);
      expect(firstRequest).toContain("任务规划器");
      expect(firstRequest).toContain("逐表比对行数");
      expect(firstRequest).toContain("安排在周三");
      expect(firstRequest).not.toMatch(/游泳|旧规定|其他工作区|助手猜测/);
      expect(result.metrics.explicitPlan).toBe(1);
      expect(JSON.stringify(chat.mock.calls)).not.toMatch(/其他工作区|旧规定/);
    } finally {
      await agent.close();
    }
  });
});
