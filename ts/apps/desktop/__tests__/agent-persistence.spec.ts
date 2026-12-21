/**
 * Desktop agent 持久化模式 e2e。
 *
 * 不启动 Electron；只验证 assembleDesktopAgent 在 dataDir 下能正确装配真实 store
 * 并完成一轮 write → close → reopen → read。
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TaskType } from "@openintj/core";
import { MockLlmClient } from "@openintj/model-runtime";
import { SqliteTaskStore } from "@openintj/storage-sqlite";
import type { StoredTaskRun } from "@openintj/taskpool";
import { afterAll, describe, expect, it, vi } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";

const RUN_E2E = process.env["OPENINTJ_E2E"] === "1";
const describeE2E = RUN_E2E ? describe : describe.skip;

const fixtures: string[] = [];
const makeDir = (label: string): string => {
  const d = mkdtempSync(join(tmpdir(), `openintj-desk-${label}-`));
  fixtures.push(d);
  return d;
};
afterAll(() => {
  for (const d of fixtures) {
    try {
      rmSync(d, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
});

describe("desktop agent (memory mode default)", () => {
  it("不传 dataDir → memory 模式", async () => {
    const a = await assembleDesktopAgent({ llmProvider: "mock" });
    expect(a.persistenceInfo.mode).toBe("memory");
    expect(a.persistenceInfo.dataDir).toBeUndefined();
    await a.close();
  });

  it("OPENINTJ_DESKTOP_NO_PERSIST=1 强制 memory 模式（即使有 dataDir）", async () => {
    const dir = makeDir("nopersist");
    const prev = process.env["OPENINTJ_DESKTOP_NO_PERSIST"];
    process.env["OPENINTJ_DESKTOP_NO_PERSIST"] = "1";
    try {
      const a = await assembleDesktopAgent({
        llmProvider: "mock",
        dataDir: dir,
      });
      expect(a.persistenceInfo.mode).toBe("memory");
      await a.close();
    } finally {
      if (prev === undefined) delete process.env["OPENINTJ_DESKTOP_NO_PERSIST"];
      else process.env["OPENINTJ_DESKTOP_NO_PERSIST"] = prev;
    }
  });

  it("status() 返回 persistence 信息", async () => {
    const a = await assembleDesktopAgent({ llmProvider: "mock" });
    const s = a.status();
    expect(s.persistence.mode).toBe("memory");
    expect(s.context.max).toBeGreaterThan(0);
    expect(s.context.ratio).toBeGreaterThanOrEqual(0);
    await a.close();
  });

  it("run() 记录的内容能被 contextEngine 召回并注入到 system prompt", async () => {
    // 这正是 TaoLoop.contextProvider 走的路径：run() 落盘 → 下一轮 build() 注入。
    const a = await assembleDesktopAgent({ llmProvider: "mock" });
    await a.run("我最喜欢喝绿茶，记住这件事");
    const snap = await a.contextEngine.build({
      query: "我最喜欢喝绿茶",
      history: [],
      taskType: TaskType.QUICK_RESPONSE,
      systemPrompt: "BASE",
      topK: 6,
    });
    expect(snap.systemPrompt).toContain("[记忆参考]");
    expect(snap.systemPrompt).toContain("绿茶");
    await a.close();
  });
});

describeE2E("desktop agent (real persistence)", { timeout: 30_000 }, () => {
  it("reopens the original explicit DAG with accepted results and a blocked successor", async () => {
    const options = {
      llmProvider: "mock",
      embedProvider: "simple",
      inputStructuring: "off",
      dataDir: makeDir("map"),
      enableTaskPool: true,
    } as const;
    const agent = await assembleDesktopAgent(options);
    const llm = new MockLlmClient();
    const chat = vi
      .spyOn(llm, "chat")
      .mockResolvedValueOnce(
        JSON.stringify({
          goal: "选型",
          steps: [
            { title: "定义容量", acceptance: "列出容量", verification: "text", dependencies: [] },
            {
              title: "确定机型",
              acceptance: "满足容量",
              blockedIf: "缺报价",
              verification: "text",
              dependencies: [1],
            },
            { title: "排序", acceptance: "按报价排序", verification: "text", dependencies: [2] },
          ],
        }),
      )
      .mockResolvedValueOnce(
        'FINAL: {"id":"s1","status":"completed","evidence":"容量 1 TB","answer":"1 TB"}',
      )
      .mockResolvedValueOnce('FINAL: {"id":"s2","status":"blocked","evidence":"缺报价"}');
    try {
      const result = await agent.run("先规划再执行，确定设备采购方案", { llm });
      expect(result.metrics.mapBlocked).toBe(1);
      expect(chat).toHaveBeenCalledTimes(3);
    } finally {
      await agent.close();
    }
    const reopened = await assembleDesktopAgent(options);
    try {
      const [run] = await reopened.taskPoolCheckpoints();
      expect(run?.status).toBe("failed");
      expect(run?.graph.nodes[1]).toMatchObject({ deps: ["s1"], params: { blockedIf: "缺报价" } });
      expect(run?.nodes[0]?.result).toMatchObject({
        finalAnswer: "1 TB",
        metrics: { mapAccepted: 1 },
      });
      expect(run?.nodes[2]?.attempt).toBe(0);
      expect(await reopened.resumeTaskRun(run!.runId)).toBeUndefined();
    } finally {
      await reopened.close();
    }
  });
  it("safely cancels an interrupted TaskPool run during startup by default", async () => {
    const dir = makeDir("taskpool-cancel");
    const dbPath = join(dir, "taskpool.sqlite");
    const stored: StoredTaskRun = {
      runId: "desktop-recovery-run",
      planId: "desktop-recovery-plan",
      status: "running",
      graph: {
        planId: "desktop-recovery-plan",
        goalIntent: "plan",
        goalInput: "写入迁移文件",
        nodes: [{ id: "a", deps: [], action: "write", description: "写文件" }],
      },
      nodes: [{ taskId: "a", state: "running", attempt: 1, updatedAt: 2 }],
      createdAt: 1,
      updatedAt: 2,
    };
    const seed = new SqliteTaskStore(dbPath, false);
    await seed.init();
    await seed.saveRun(stored);
    await seed.close();

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      dataDir: dir,
      enableTaskPool: true,
    });

    expect(agent.taskPoolRecovery).toEqual({
      policy: "cancel",
      found: 1,
      resumed: 0,
      completed: 0,
      cancelled: 1,
      failed: 0,
    });
    await agent.close();

    const verify = new SqliteTaskStore(dbPath, false);
    await verify.init();
    expect((await verify.loadRun(stored.runId))?.status).toBe("cancelled");
    await verify.close();
  });

  it("dataDir → 写入 → 重启 → 读回", async () => {
    const dir = makeDir("roundtrip");
    const a1 = await assembleDesktopAgent({
      llmProvider: "mock",
      dataDir: dir,
    });
    expect(a1.persistenceInfo.mode).toBe("real");
    expect(a1.persistenceInfo.dataDir).toBe(dir);
    a1.persistentStore.addLongTerm("我会下围棋", { importance: 0.7 });
    await a1.persistentStore.awaitPendingWrites();
    await a1.close();

    const a2 = await assembleDesktopAgent({
      llmProvider: "mock",
      dataDir: dir,
    });
    const stats = a2.memory.getStats();
    expect(stats.counts.long_term).toBeGreaterThanOrEqual(1);
    const all = await a2.persistentStore.metadataStore.listFragmentMeta({});
    expect(all.some((m) => m.memoryType === "long_term")).toBe(true);
    await a2.close();
  });
});
