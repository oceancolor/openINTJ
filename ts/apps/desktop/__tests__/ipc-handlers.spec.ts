import { describe, expect, it, vi } from "vitest";
import {
  ChatRequestSchema,
  ChatResponseSchema,
  DormantDecisionResponseSchema,
  DormantListResponseSchema,
  DormantMineResponseSchema,
  DormantPersonaResponseSchema,
  IPC,
  MemoryQueryRequestSchema,
  SkillActiveResponseSchema,
  SkillCatalogResponseSchema,
  SkillDecisionResponseSchema,
  SkillDistillResponseSchema,
  SkillListResponseSchema,
  StatusResponseSchema,
} from "../src/shared/ipc-protocol.js";

// 我们 mock electron 模块（CI 中无法启动真实 Electron）
vi.mock("electron", () => ({
  ipcMain: {
    handle: vi.fn(),
    removeHandler: vi.fn(),
  },
  contextBridge: {},
  ipcRenderer: {},
  app: {},
  BrowserWindow: Object.assign(class {}, { fromWebContents: () => null }),
  shell: {
    openPath: vi.fn(async () => ""),
    showItemInFolder: vi.fn(),
  },
}));

import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { assembleDesktopAgent } from "../src/main/agent.js";
import { createConfigService } from "../src/main/config-store.js";
import { type IpcDeps, registerIpcHandlers } from "../src/main/ipc-handlers.js";
import { createWorkbenchStore } from "../src/main/workbench-store.js";
import { formatPlanMessage } from "../src/renderer/plan-message.js";
import {
  WorkspaceInfoSchema,
  WorkspaceReadResponseSchema,
  WorkspaceWriteResponseSchema,
} from "../src/shared/ipc-protocol.js";

type Handlers = Map<string, (e: unknown, p?: unknown) => unknown>;
const makeFakeIpc = (handlers: Handlers): Parameters<typeof registerIpcHandlers>[2] =>
  ({
    handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
    removeHandler: () => {},
  }) as unknown as Parameters<typeof registerIpcHandlers>[2];

describe("IPC handler registration", () => {
  it("registers all openintj.* channels", async () => {
    const handle = vi.fn();
    const removeHandler = vi.fn();
    const fakeIpc = {
      handle,
      removeHandler,
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    const reg = registerIpcHandlers(agent, undefined, fakeIpc);

    const calledChannels = handle.mock.calls.map((c) => c[0] as string);
    expect(calledChannels).toContain(IPC.PING);
    expect(calledChannels).toContain(IPC.STATUS);
    expect(calledChannels).toContain(IPC.CHAT);
    expect(calledChannels).toContain(IPC.MEMORY_QUERY);
    expect(calledChannels).toContain(IPC.AUDIT_RECENT);
    expect(calledChannels).toContain(IPC.WINDOW_CHROME);
    expect(calledChannels).toContain(IPC.WORKBENCH_MESSAGES_CLEAR);
    expect(calledChannels).toContain(IPC.COMMANDS_INVOKE);
    expect(calledChannels).toContain(IPC.AGENT_STEER);
    expect(calledChannels).toContain(IPC.AGENT_INJECT);
    expect(calledChannels).toContain(IPC.AGENT_CANCEL);
    expect(calledChannels).toContain(IPC.APPROVAL_LIST);
    expect(calledChannels).toContain(IPC.APPROVAL_DECIDE);
    expect(calledChannels).toContain(IPC.GRANTS_LIST);
    expect(calledChannels).toContain(IPC.GRANTS_GRANT);
    expect(calledChannels).toContain(IPC.GRANTS_REVOKE);
    expect(calledChannels).toContain(IPC.PROFILE_LIST);
    expect(calledChannels).toContain(IPC.PROFILE_UPSERT);
    expect(calledChannels).toContain(IPC.PROFILE_REMOVE);
    expect(calledChannels).toContain(IPC.PROFILE_EXPORT);
    expect(calledChannels).toContain(IPC.SCHEDULE_LIST);
    expect(calledChannels).toContain(IPC.SCHEDULE_ADD);
    expect(calledChannels).toContain(IPC.SCHEDULE_UPDATE);
    expect(calledChannels).toContain(IPC.SCHEDULE_REMOVE);
    expect(calledChannels).toContain(IPC.IDENTITY_PERSONS);
    expect(calledChannels).toContain(IPC.IDENTITY_RESOLVE);
    expect(calledChannels).toContain(IPC.IDENTITY_CONFIRM);
    expect(calledChannels).toContain(IPC.IDENTITY_ASSERT);
    expect(calledChannels).toContain(IPC.IDENTITY_UNLINK);
    expect(calledChannels).toContain(IPC.CONNECTORS_LIST);
    expect(calledChannels).toContain(IPC.TASKPOOL_CHECKPOINTS);
    expect(calledChannels).toContain(IPC.TASKPOOL_RESUME);
    expect(calledChannels).toContain(IPC.TASKPOOL_CANCEL);
    expect(calledChannels).toContain(IPC.SUBAGENTS_LIST);
    expect(calledChannels).toContain(IPC.CHANNELS_LIST);
    expect(calledChannels).toContain(IPC.CHANNELS_TEST);
    expect(calledChannels).toContain(IPC.SYNC_EXPORT);
    expect(calledChannels).toContain(IPC.SYNC_IMPORT);
    expect(calledChannels).toContain(IPC.VOICE_TRANSCRIBE);

    reg.unregister();
    expect(removeHandler.mock.calls.length).toBeGreaterThanOrEqual(5);
  });

  it("PING handler returns ok", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => {
        handlers.set(ch, cb);
      },
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r = (await handlers.get(IPC.PING)?.({}, undefined)) as {
      ok: boolean;
      ts: number;
    };
    expect(r.ok).toBe(true);
    expect(typeof r.ts).toBe("number");
  });

  it("CHAT handler returns final answer in mock mode", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const result = (await handlers.get(IPC.CHAT)?.({}, { query: "你好" })) as {
      finalAnswer: string;
      status: string;
    };
    expect(typeof result.finalAnswer).toBe("string");
    expect(result.finalAnswer.length).toBeGreaterThan(0);
  });

  it("CHAT handler validates request body", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r = (await handlers.get(IPC.CHAT)?.({}, { invalid: "x" })) as {
      error?: string;
    };
    expect(r.error).toBe("invalid_request");
  });

  it("CHAT persists a conversation turn and uses its selected model", async () => {
    const handlers: Handlers = new Map();
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: mkdtempSync(join(tmpdir(), "ointj-ws-")),
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    workbench.updateConversation(conversation.id, { modelProfileId: "glm-5.2" });
    const selectedClient = {
      chat: vi.fn(async () => "FINAL: 来自 GLM"),
      visionChat: vi.fn(async () => "vision"),
      getStatus: () => ({
        provider: "glm",
        model: "glm-5.2",
        available: true,
        mode: "live" as const,
        status: "connected",
        visionSupported: false,
      }),
    };
    const modelRegistry = {
      list: () => [],
      resolve: vi.fn(async () => selectedClient),
      test: vi.fn(async () => ({ ok: true, provider: "glm", model: "glm-5.2" })),
      clear: vi.fn(),
    };
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      workbench,
      modelRegistry,
    });

    const result = (await handlers.get(IPC.CHAT)?.(
      {},
      { query: "继续", conversationId: conversation.id },
    )) as { finalAnswer: string; provider: string };

    expect(result.finalAnswer).toBe("来自 GLM");
    expect(result.provider).toBe("glm");
    expect(modelRegistry.resolve).toHaveBeenCalledWith("glm-5.2");
    expect(workbench.listMessages(conversation.id).map((entry) => entry.role)).toEqual([
      "user",
      "assistant",
    ]);
    expect(workbench.listJournal(conversation.id).map((event) => event.type)).toEqual(
      expect.arrayContaining(["turn.start", "user", "assistant", "turn.end"]),
    );
    await handlers.get(IPC.CHAT)?.({}, { query: "再继续", conversationId: conversation.id });
    const secondCallMessages = selectedClient.chat.mock.calls.at(-1)?.[0] as Array<{
      role: string;
      content: string;
    }>;
    expect(secondCallMessages).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ role: "user", content: "继续" }),
        expect.objectContaining({ role: "assistant", content: "来自 GLM" }),
      ]),
    );
    workbench.close();
  });

  it("CHAT projects only the current plan's checkpoints and judgment without raw receipts", async () => {
    const handlers: Handlers = new Map();
    const workbench = createWorkbenchStore({ dbPath: ":memory:", defaultWorkspaceRoot: tmpdir() });
    const conversationId = workbench.bootstrap().conversations[0]!.id;
    const agent = await assembleDesktopAgent({ llmProvider: "mock", embedProvider: "simple" });
    const reg = registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { workbench });
    try {
      const run = agent.run.bind(agent);
      vi.spyOn(agent, "run").mockImplementationOnce(async (query, opts) => {
        const turnId = opts!.journal!.turnId;
        const journal = workbench.journal();
        const steps = [
          { id: "s1", title: "检查容量", acceptance: "容量清单", dependencies: [] },
          { id: "s2", title: "备份", acceptance: "校验和匹配", dependencies: ["s1"] },
          { id: "s3", title: "切换", acceptance: "流量验证", dependencies: ["s2"] },
        ];
        const plan = {
          type: "plan.created",
          source: "llm",
          conversationId,
          turnId,
          steps,
        } as const;
        const receipt = {
          type: "plan.step",
          conversationId,
          turnId,
          status: "completed",
          accepted: true,
          detail: '{"answer":"INTERNAL_RECEIPT"}',
        } as const;
        journal.append({ ...plan, goal: "旧方案" });
        journal.append({ ...receipt, stepId: "s3" });
        journal.append({
          ...plan,
          goal: "迁移",
          judgment: {
            stance: "challenge",
            assumptions: ["空间足够"],
            facts: ["仅剩 2 GB"],
            objections: ["快照可能失败"],
            alternatives: ["扩容后再备份"],
          },
        });
        journal.append({
          ...receipt,
          stepId: "s1",
          repair: { method: "local", reason: "calculation" },
        });
        journal.append({
          ...receipt,
          stepId: "s2",
          status: "blocked",
          accepted: false,
          detail: "空间不足",
        });
        journal.append({ ...receipt, stepId: "s3", turnId: "another-turn" });
        return run(query, opts);
      });
      const response = await handlers.get(IPC.CHAT)?.({}, { query: "继续", conversationId });
      const plan = ChatResponseSchema.parse(response).plan!;
      expect(JSON.stringify(response)).not.toContain("INTERNAL_RECEIPT");
      expect(plan.steps.map((s) => s.status)).toEqual(["completed", "blocked", undefined]);
      const message = formatPlanMessage(plan);
      expect(message).toContain("已验收 1/3");
      expect(message).toContain("本地修复");
      expect(plan.steps[0]?.repairMethod).toBe("local");
      expect(plan.steps[1]?.repairMethod).toBeUndefined();
      expect(message).toContain("待验证：空间足够");
      expect(message).toContain("异议：快照可能失败");
      expect(message).toContain("备选：扩容后再备份");
      expect(message).toContain("[受阻] 备份（依赖：1，验收：校验和匹配） · 空间不足");
      expect(message).toContain("[未验收] 切换");
    } finally {
      reg.unregister();
      await agent.close();
      workbench.close();
    }
  });

  it("does not infer completion from a legacy plan or an unaccepted step", () => {
    const step = { id: "s1", title: "检查容量", acceptance: "容量清单" };
    const plan = { goal: "迁移", source: "llm", steps: [step] };
    expect(formatPlanMessage(plan)).toBe("【执行计划】迁移\n1. 检查容量（验收：容量清单）");
    const content = formatPlanMessage({
      ...plan,
      steps: [{ ...step, status: "completed", accepted: false }],
    });
    expect(content).toContain("已验收 0/1");
    expect(content).toContain("[未验收]");
    const executed = {
      ...plan,
      steps: [{ ...step, status: "completed" as const, accepted: true }],
    };
    expect(formatPlanMessage({ ...executed, delivery: "unverified" })).toContain("交付未独立核实");
    expect(formatPlanMessage({ ...executed, delivery: "contradicted" })).toContain("交付核验失败");
    expect(formatPlanMessage({ ...executed, delivery: "verified" })).toContain("交付已核实");
    const draft = formatPlanMessage({
      ...plan,
      advisoryOnly: true,
      steps: [{ ...step, blockedIf: "无容量记录", status: "completed", accepted: true }],
    });
    expect(draft).toContain("仅供参考");
    expect(draft).toContain("暂停条件：无容量记录");
    expect(draft).not.toContain("已验收");
  });

  it("WORKBENCH_MESSAGES_CLEAR deletes persisted conversation messages", async () => {
    const handlers: Handlers = new Map();
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: mkdtempSync(join(tmpdir(), "ointj-ws-")),
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    workbench.appendMessage({
      conversationId: conversation.id,
      role: "user",
      content: "hello",
    });
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { workbench });

    const result = (await handlers.get(IPC.WORKBENCH_MESSAGES_CLEAR)?.({}, conversation.id)) as {
      ok?: boolean;
    };
    expect(result.ok).toBe(true);
    expect(workbench.listMessages(conversation.id)).toEqual([]);
    expect(workbench.listJournal(conversation.id).at(-1)).toMatchObject({
      type: "session.cleared",
      command: "/clear",
    });
    workbench.close();
  });

  it("CHAT /clear deletes persisted messages without calling the model", async () => {
    const handlers: Handlers = new Map();
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: mkdtempSync(join(tmpdir(), "ointj-ws-")),
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    workbench.appendMessage({
      conversationId: conversation.id,
      role: "user",
      content: "hello",
    });
    const selectedClient = {
      chat: vi.fn(async () => "FINAL: should not run"),
      visionChat: vi.fn(async () => "vision"),
      getStatus: () => ({
        provider: "glm",
        model: "glm-5.2",
        available: true,
        mode: "live" as const,
        status: "connected",
        visionSupported: false,
      }),
    };
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      workbench,
      modelRegistry: {
        list: () => [],
        resolve: vi.fn(async () => selectedClient),
        test: vi.fn(async () => ({ ok: true })),
        clear: vi.fn(),
      },
    });

    const result = (await handlers.get(IPC.CHAT)?.(
      {},
      { query: "/clear", conversationId: conversation.id },
    )) as { finalAnswer?: string };
    expect(result.finalAnswer).toBe("对话已清空。");
    expect(result).toMatchObject({ command: { name: "/clear", kind: "ok" } });
    expect(selectedClient.chat).not.toHaveBeenCalled();
    expect(workbench.listMessages(conversation.id)).toEqual([]);
    expect(workbench.listJournal(conversation.id).at(-1)?.type).toBe("session.cleared");
    workbench.close();
  });

  it("COMMANDS_INVOKE runs /compact as a stub and rejects unknown commands", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    const compact = (await handlers.get(IPC.COMMANDS_INVOKE)?.({}, { text: "/compact" })) as {
      name?: string;
      result?: { kind: string };
    };
    expect(compact.name).toBe("/compact");
    expect(compact.result?.kind).toBe("error");
    const unknown = (await handlers.get(IPC.COMMANDS_INVOKE)?.({}, { text: "/foo" })) as {
      error?: string;
    };
    expect(unknown.error).toBe("unknown_command");
  });

  it("CHAT unknown /foo still calls the model", async () => {
    const handlers: Handlers = new Map();
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: mkdtempSync(join(tmpdir(), "ointj-ws-")),
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    const selectedClient = {
      chat: vi.fn(async () => "FINAL: literal slash"),
      visionChat: vi.fn(async () => "vision"),
      getStatus: () => ({
        provider: "glm",
        model: "glm-5.2",
        available: true,
        mode: "live" as const,
        status: "connected",
        visionSupported: false,
      }),
    };
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      workbench,
      modelRegistry: {
        list: () => [],
        resolve: vi.fn(async () => selectedClient),
        test: vi.fn(async () => ({ ok: true })),
        clear: vi.fn(),
      },
    });

    const result = (await handlers.get(IPC.CHAT)?.(
      {},
      { query: "/foo", conversationId: conversation.id },
    )) as { command?: unknown; finalAnswer?: string };
    expect(result.command).toBeUndefined();
    expect(selectedClient.chat).toHaveBeenCalled();
    expect(result.finalAnswer).toContain("literal slash");
    workbench.close();
  });

  it("RFC-013 grants can be granted, listed and revoked over IPC", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    const grant = (await handlers.get(IPC.GRANTS_GRANT)?.(
      {},
      { tool: "write_file", risk: "write", scope: "notes/", ttlMs: 60_000 },
    )) as { id?: string; tool?: string };
    expect(grant.tool).toBe("write_file");
    const listed = (await handlers.get(IPC.GRANTS_LIST)?.({}, undefined)) as unknown[];
    expect(listed).toHaveLength(1);
    expect(await handlers.get(IPC.APPROVAL_LIST)?.({}, undefined)).toEqual([]);
    const revoked = (await handlers.get(IPC.GRANTS_REVOKE)?.({}, grant.id)) as { ok?: boolean };
    expect(revoked.ok).toBe(true);
    expect(await handlers.get(IPC.GRANTS_LIST)?.({}, undefined)).toEqual([]);
  });

  it("RFC-014 profile entries can be upserted, listed, exported and removed over IPC", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    const entry = (await handlers.get(IPC.PROFILE_UPSERT)?.(
      {},
      { section: "preferences", key: "editor", value: "VS Code" },
    )) as { id?: string; value?: string; source?: string };
    expect(entry.value).toBe("VS Code");
    expect(entry.source).toBe("user");
    const listed = (await handlers.get(IPC.PROFILE_LIST)?.({}, undefined)) as unknown[];
    expect(listed).toHaveLength(1);
    const exported = (await handlers.get(IPC.PROFILE_EXPORT)?.({}, undefined)) as {
      profile?: string;
    };
    expect(exported.profile).toContain("VS Code");
    const removed = (await handlers.get(IPC.PROFILE_REMOVE)?.({}, entry.id)) as { ok?: boolean };
    expect(removed.ok).toBe(true);
    expect(await handlers.get(IPC.PROFILE_LIST)?.({}, undefined)).toEqual([]);
    const invalid = (await handlers.get(IPC.PROFILE_UPSERT)?.(
      {},
      { section: "bogus", key: "x", value: "y" },
    )) as { error?: string };
    expect(invalid.error).toBe("invalid_request");
  });

  it("RFC-015 schedule jobs can be added, listed, paused and removed over IPC", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    const job = (await handlers.get(IPC.SCHEDULE_ADD)?.(
      {},
      { title: "晨报", prompt: "汇总昨夜动态", trigger: { kind: "daily", time: "09:00" } },
    )) as { id?: string; enabled?: boolean; nextRunAt?: number };
    expect(job.enabled).toBe(true);
    expect(job.nextRunAt).toBeGreaterThan(Date.now());
    const listed = (await handlers.get(IPC.SCHEDULE_LIST)?.({}, undefined)) as unknown[];
    expect(listed).toHaveLength(1);
    const paused = (await handlers.get(IPC.SCHEDULE_UPDATE)?.(
      {},
      { id: job.id, patch: { enabled: false } },
    )) as { enabled?: boolean };
    expect(paused.enabled).toBe(false);
    const removed = (await handlers.get(IPC.SCHEDULE_REMOVE)?.({}, job.id)) as { ok?: boolean };
    expect(removed.ok).toBe(true);
    expect(await handlers.get(IPC.SCHEDULE_LIST)?.({}, undefined)).toEqual([]);
    const invalid = (await handlers.get(IPC.SCHEDULE_ADD)?.(
      {},
      { title: "x", prompt: "y", trigger: { kind: "daily", time: "25:00" } },
    )) as { error?: string };
    expect(invalid.error).toBe("invalid_request");
  });

  it("RFC-016 connectors.list returns connector statuses over IPC", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    const statuses = (await handlers.get(IPC.CONNECTORS_LIST)?.({}, undefined)) as Array<{
      id: string;
      ok: boolean;
    }>;
    expect(Array.isArray(statuses)).toBe(true);
  });

  it("RFC-012 taskpool checkpoint IPC returns empty list and rejects unknown runs", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    expect(await handlers.get(IPC.TASKPOOL_CHECKPOINTS)?.({}, undefined)).toEqual([]);
    expect(await handlers.get(IPC.TASKPOOL_RESUME)?.({}, "missing-run")).toEqual({
      error: "not_found_or_not_resumable",
    });
    expect(await handlers.get(IPC.TASKPOOL_CANCEL)?.({}, "missing-run")).toEqual({
      error: "not_found_or_not_cancellable",
    });
  });

  it("RFC-012 §3 subagents.list returns run records over IPC", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    expect(await handlers.get(IPC.SUBAGENTS_LIST)?.({}, undefined)).toEqual([]);
  });

  it("RFC-018 channels IPC lists statuses and rejects unknown test targets", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    expect(await handlers.get(IPC.CHANNELS_LIST)?.({}, undefined)).toEqual([]);
    expect(await handlers.get(IPC.CHANNELS_TEST)?.({}, "nope")).toEqual({
      error: "channel_not_found",
    });
  });

  it("RFC-020 identity IPC: assert → persons → unlink; resolve stays offline for phone seeds", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    const person = (await handlers.get(IPC.IDENTITY_ASSERT)?.(
      {},
      { platform: "wechat", kind: "wechat", value: "ben_dev_01" },
    )) as { id?: string; accounts?: Array<{ id: string; source: string }> };
    expect(person.accounts?.[0]?.source).toBe("manual");
    const persons = (await handlers.get(IPC.IDENTITY_PERSONS)?.({}, undefined)) as unknown[];
    expect(persons).toHaveLength(1);
    // Phone seeds never hit the network (Gravatar is email-only) and the
    // corpus is empty in tests, so resolve must return zero proposals.
    const resolved = (await handlers.get(IPC.IDENTITY_RESOLVE)?.(
      {},
      { kind: "phone", value: "13800138000" },
    )) as { proposals?: unknown[]; reports?: Array<{ ok: boolean }> };
    expect(resolved.proposals).toEqual([]);
    expect(resolved.reports?.every((r) => r.ok)).toBe(true);
    const unlinked = (await handlers.get(IPC.IDENTITY_UNLINK)?.(
      {},
      { accountId: person.accounts![0]!.id },
    )) as { removed?: boolean; personRemoved?: boolean };
    expect(unlinked).toEqual({ removed: true, personRemoved: true });
    expect(await handlers.get(IPC.IDENTITY_PERSONS)?.({}, undefined)).toEqual([]);
    const invalid = (await handlers.get(IPC.IDENTITY_RESOLVE)?.({}, { value: "" })) as {
      error?: string;
    };
    expect(invalid.error).toBe("invalid_request");

    // Writeback: a primary email asserted on a fresh agent mirrors into the
    // profile identity section with identity-graph provenance.
    const agent2 = await assembleDesktopAgent({ llmProvider: "mock" });
    const handlers2: Handlers = new Map();
    registerIpcHandlers(agent2, undefined, makeFakeIpc(handlers2));
    await handlers2.get(IPC.IDENTITY_ASSERT)?.(
      {},
      { displayName: "Ben", platform: "gravatar", kind: "email", value: "ben@example.com" },
    );
    const profile = (await handlers2.get(IPC.PROFILE_LIST)?.({}, undefined)) as Array<{
      section: string;
      key: string;
      value: string;
      provenance?: string;
    }>;
    expect(profile).toContainEqual(
      expect.objectContaining({
        section: "identity",
        key: "email",
        value: "ben@example.com",
        provenance: "identity-graph",
      }),
    );
  });

  it("RFC-020/019 sync IPC round-trips the identity graph (schema must not strip it)", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    agent.identity.assertAccount({
      platform: "gravatar",
      kind: "email",
      value: "ben@example.com",
    });
    const bundle = (await handlers.get(IPC.SYNC_EXPORT)?.({}, undefined)) as {
      identity?: { persons: unknown[] };
    };
    expect(bundle.identity?.persons).toHaveLength(1);

    const handlers2: Handlers = new Map();
    const agent2 = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent2, undefined, makeFakeIpc(handlers2));
    const imported = (await handlers2.get(IPC.SYNC_IMPORT)?.({}, bundle)) as {
      report?: { identityPersonsAdded: number };
      error?: string;
    };
    expect(imported.error).toBeUndefined();
    expect(imported.report?.identityPersonsAdded).toBe(1);
    expect(agent2.identity.listPersons()).toHaveLength(1);
  });

  it("RFC-019 sync IPC round-trips a bundle; voice reports unconfigured STT", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));
    agent.profile.upsert({ section: "identity", key: "name", value: "Ben" });
    const bundle = (await handlers.get(IPC.SYNC_EXPORT)?.({}, undefined)) as {
      version: number;
    };
    expect(bundle.version).toBe(1);
    const imported = (await handlers.get(IPC.SYNC_IMPORT)?.({}, bundle)) as {
      report?: { profileSkipped: number };
      error?: string;
    };
    expect(imported.error).toBeUndefined();
    expect(imported.report?.profileSkipped).toBe(1);
    expect(await handlers.get(IPC.SYNC_IMPORT)?.({}, { version: 9 })).toMatchObject({
      error: "invalid_bundle",
    });
    expect(
      await handlers.get(IPC.VOICE_TRANSCRIBE)?.(
        {},
        { audioBase64: "AA==", mimeType: "audio/wav" },
      ),
    ).toEqual({ error: "stt_not_configured" });
  });

  it("CHAT persists clarification understanding cards without auto-writing artifacts", async () => {
    let seq = 0;
    const handlers: Handlers = new Map();
    const root = mkdtempSync(join(tmpdir(), "openintj-ipc-clarify-"));
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: root,
      now: () => 3_000 + seq++,
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { workbench });

    const result = (await handlers.get(IPC.CHAT)?.(
      {},
      { query: "部署到生产。", conversationId: conversation.id },
    )) as {
      finalAnswer: string;
      inputStructure?: { action: string; questions: string[] };
    };

    expect(result.inputStructure?.action).toBe("clarify");
    expect(result.finalAnswer).toMatch(/环境|集群|域名/);
    const messages = workbench.listMessages(conversation.id);
    expect(messages.map((entry) => entry.role)).toEqual(["user", "assistant"]);
    expect(messages[0]?.content).toBe("部署到生产。");
    expect(messages[1]).toMatchObject({
      messageKind: "clarification",
      inputStructure: { action: "clarify" },
    });
    workbench.close();
    rmSync(root, { recursive: true, force: true });
  });

  it("CHAT materializes a requested file when the model omits write_file", async () => {
    const handlers: Handlers = new Map();
    const root = mkdtempSync(join(tmpdir(), "openintj-artifact-"));
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: root,
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    const selectedClient = {
      chat: vi.fn(async () => "FINAL: # 项目报告\n\n内容已完成。"),
      visionChat: vi.fn(async () => "vision"),
      getStatus: () => ({
        provider: "hunyuan",
        model: "hy4",
        available: true,
        mode: "live" as const,
        status: "connected",
        visionSupported: false,
      }),
    };
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      workspaceDir: root,
    });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      workbench,
      modelRegistry: {
        list: () => [],
        resolve: vi.fn(async () => selectedClient),
        test: vi.fn(async () => ({ ok: true, provider: "hunyuan", model: "hy4" })),
        clear: vi.fn(),
      },
    });

    const result = (await handlers.get(IPC.CHAT)?.(
      {},
      {
        query: "请生成 report.md 文件",
        conversationId: conversation.id,
        modelProfileId: "hunyuan-hy4",
      },
    )) as { finalAnswer: string };

    expect(readFileSync(join(root, "report.md"), "utf8")).toContain("项目报告");
    expect(result.finalAnswer).toContain("已写入工作区：`report.md`");
    await agent.close();
    workbench.close();
    rmSync(root, { recursive: true, force: true });
  });

  it("CHAT materializes an SVG cover when the model skips write_file", async () => {
    const handlers: Handlers = new Map();
    const root = mkdtempSync(join(tmpdir(), "openintj-cover-"));
    const workbench = createWorkbenchStore({
      dbPath: ":memory:",
      defaultWorkspaceRoot: root,
    });
    const conversation = workbench.bootstrap().conversations[0]!;
    const selectedClient = {
      chat: vi.fn(async () => "FINAL: 先检查 Python 与 PIL。"),
      visionChat: vi.fn(async () => "vision"),
      getStatus: () => ({
        provider: "hunyuan",
        model: "hy4",
        available: true,
        mode: "live" as const,
        status: "connected",
        visionSupported: false,
      }),
    };
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      workspaceDir: root,
    });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      workbench,
      modelRegistry: {
        list: () => [],
        resolve: vi.fn(async () => selectedClient),
        test: vi.fn(async () => ({ ok: true, provider: "hunyuan", model: "hy4" })),
        clear: vi.fn(),
      },
    });

    const result = (await handlers.get(IPC.CHAT)?.(
      {},
      {
        query: "请生成一张以「大厂病」为主题的评论文章封面图",
        conversationId: conversation.id,
        modelProfileId: "hunyuan-hy4",
      },
    )) as { finalAnswer: string };

    const svgPath = join(root, "artifacts", conversation.taskId, "cover.svg");
    expect(readFileSync(svgPath, "utf8")).toContain("大厂病");
    expect(result.finalAnswer).toMatch(/已写入工作区：`artifacts\/.+\/cover\.svg`/);
    expect(
      (result as { artifacts?: Array<{ path: string; kind: string }> }).artifacts?.[0],
    ).toMatchObject({
      kind: "image",
    });
    expect(selectedClient.chat).not.toHaveBeenCalled();
    await agent.close();
    workbench.close();
    rmSync(root, { recursive: true, force: true });
  });

  it("STATUS returns 4-plane snapshot", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r = (await handlers.get(IPC.STATUS)?.({}, undefined)) as Record<string, unknown>;
    expect(r).toHaveProperty("llm");
    expect(r).toHaveProperty("memory");
    expect(r).toHaveProperty("governance");
    expect(r).toHaveProperty("tools");
  });

  it("MEMORY_QUERY returns recent fragments after a chat", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    await handlers.get(IPC.CHAT)?.({}, { query: "我想喝咖啡" });
    const r = (await handlers.get(IPC.MEMORY_QUERY)?.({}, { topK: 5 })) as Array<{
      memoryType: string;
    }>;
    expect(Array.isArray(r)).toBe(true);
    expect(r.length).toBeGreaterThan(0);
  });

  it("schema validation: ChatRequest accepts query, MemoryQueryRequest defaults topK", () => {
    expect(ChatRequestSchema.safeParse({ query: "x" }).success).toBe(true);
    expect(ChatRequestSchema.safeParse({}).success).toBe(false);
    const m = MemoryQueryRequestSchema.parse({});
    expect(m.topK).toBe(10);
  });

  // ---------- RFC-003 装配（Phase 3.3.D） ----------

  it("MEMORY_QUERY ?mode=hybrid 走 BM25 + cosine 双路", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock", embedProvider: "simple" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    await agent.persistentStore.addLongTermAsync("machine learning frameworks pytorch", {
      taskTags: ["ml"],
      importance: 0.7,
    });
    await agent.persistentStore.addLongTermAsync("cooking pasta recipe italian", {
      taskTags: ["food"],
      importance: 0.4,
    });
    await agent.persistentStore.awaitPendingWrites();

    const r = (await handlers.get(IPC.MEMORY_QUERY)?.(
      {},
      {
        query: "machine learning",
        topK: 5,
        mode: "hybrid",
      },
    )) as Array<{ fragmentId: string; content: string; score?: number }>;
    expect(Array.isArray(r)).toBe(true);
    expect(r.length).toBeGreaterThan(0);
    // hybrid 模式应该把 ML doc 排在 food doc 前
    expect(r[0]!.content).toContain("machine learning");
  });

  it("Dormant IPC 未启用时返回 dormant_not_enabled", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r = (await handlers.get(IPC.DORMANT_MINE)?.({}, undefined)) as {
      error?: string;
    };
    expect(r.error).toBe("dormant_not_enabled");

    const r2 = (await handlers.get(IPC.DORMANT_LIST)?.({}, undefined)) as {
      error?: string;
    };
    expect(r2.error).toBe("dormant_not_enabled");
  });

  it("Dormant 完整 IPC 链路：mine → list → approve → persona", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
      dormantOpts: {
        minerOpts: {
          ngramSize: 2,
          minFrequency: 2,
          minConfidence: 0.3,
          llmExtract: async (ngram) => ({
            description: `desktop 偏好: ${ngram}`,
            category: "preference",
          }),
        },
      },
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    // 喂事件
    for (let i = 0; i < 5; i++) {
      agent.dormant!.record("绿 茶 健 康", "user", { iter: i });
    }

    const mineRes = (await handlers.get(IPC.DORMANT_MINE)?.({}, undefined)) as {
      scannedEvents: number;
      proposals: Array<{ proposalId: string; status: string }>;
    };
    expect(mineRes.scannedEvents).toBe(5);
    expect(mineRes.proposals.length).toBeGreaterThan(0);

    const listRes = (await handlers.get(IPC.DORMANT_LIST)?.(
      {},
      {
        status: "pending",
      },
    )) as { total: number; proposals: Array<{ proposalId: string }> };
    expect(listRes.total).toBeGreaterThan(0);

    const first = listRes.proposals[0]!;
    const approveRes = (await handlers.get(IPC.DORMANT_APPROVE)?.(
      {},
      {
        proposalId: first.proposalId,
      },
    )) as { status: string };
    expect(approveRes.status).toBe("applied");

    const persona = (await handlers.get(IPC.DORMANT_PERSONA)?.({}, undefined)) as {
      preferences: Record<string, unknown>;
      meta: { version: number };
    };
    expect(Object.keys(persona.preferences).length).toBeGreaterThan(0);
    expect(persona.meta.version).toBe(1);
  });

  it("STATUS 暴露 retrievalMode 和 dormant 状态", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      retrievalMode: "hybrid",
      enableDormant: true,
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r = (await handlers.get(IPC.STATUS)?.({}, undefined)) as {
      retrievalMode: string;
      dormant?: { enabled: boolean };
    };
    expect(r.retrievalMode).toBe("hybrid");
    expect(r.dormant?.enabled).toBe(true);
  });

  it("registerIpcHandlers 注册所有 Dormant channel", async () => {
    const handle = vi.fn();
    const removeHandler = vi.fn();
    const fakeIpc = { handle, removeHandler } as unknown as Parameters<
      typeof registerIpcHandlers
    >[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
    });
    const reg = registerIpcHandlers(agent, undefined, fakeIpc);
    const channels = handle.mock.calls.map((c) => c[0] as string);
    expect(channels).toContain(IPC.DORMANT_MINE);
    expect(channels).toContain(IPC.DORMANT_LIST);
    expect(channels).toContain(IPC.DORMANT_APPROVE);
    expect(channels).toContain(IPC.DORMANT_REJECT);
    expect(channels).toContain(IPC.DORMANT_PERSONA);
    reg.unregister();
    // 5 个原本的 + 5 个 dormant = 至少 10
    expect(removeHandler.mock.calls.length).toBeGreaterThanOrEqual(10);
  });

  // ---------- Phase 3.5 #9.B：UI 装配前的 IPC 形状契约 ----------

  it("STATUS 返回值通过 StatusResponseSchema 全字段校验（含 dormant + retrievalMode + persistence）", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
      retrievalMode: "hybrid",
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const raw = await handlers.get(IPC.STATUS)?.({}, undefined);
    const parsed = StatusResponseSchema.safeParse(raw);
    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.dormant?.enabled).toBe(true);
      expect(parsed.data.retrievalMode).toBe("hybrid");
      // mock 装配 memory 模式
      expect(parsed.data.persistence?.mode ?? "memory").toBe("memory");
      expect(parsed.data.skills).toEqual({
        enabled: false,
        learning: false,
        catalogSize: 0,
        pendingProposals: 0,
        activeSkills: 0,
      });
    }
  });

  it("DORMANT_MINE 返回通过 DormantMineResponseSchema 校验", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
      dormantOpts: {
        minerOpts: {
          ngramSize: 2,
          minFrequency: 2,
          minConfidence: 0.3,
          llmExtract: async (n) => ({ description: n, category: "preference" }),
        },
      },
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    for (let i = 0; i < 3; i++) agent.dormant!.record("绿 茶", "user");
    const raw = await handlers.get(IPC.DORMANT_MINE)?.({}, undefined);
    const parsed = DormantMineResponseSchema.safeParse(raw);
    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.scannedEvents).toBe(3);
      expect(parsed.data.proposals.length).toBeGreaterThan(0);
    }
  });

  it("DORMANT_LIST 默认（无 status）返回所有 proposals + schema 校验", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
      dormantOpts: {
        minerOpts: {
          ngramSize: 2,
          minFrequency: 2,
          minConfidence: 0.3,
          llmExtract: async (n) => ({ description: n, category: "preference" }),
        },
      },
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    for (let i = 0; i < 3; i++) agent.dormant!.record("aa bb", "user");
    await handlers.get(IPC.DORMANT_MINE)?.({}, undefined);

    // 不传 status → all
    const raw = await handlers.get(IPC.DORMANT_LIST)?.({}, {});
    const parsed = DormantListResponseSchema.safeParse(raw);
    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.total).toBeGreaterThan(0);
      expect(parsed.data.proposals[0]!.patternDescription).toBeDefined();
      expect(parsed.data.proposals[0]!.confidence).toBeGreaterThan(0);
    }
  });

  it("DORMANT_REJECT 返回 status=rejected + 不污染 persona", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
      dormantOpts: {
        minerOpts: {
          ngramSize: 2,
          minFrequency: 2,
          minConfidence: 0.3,
          llmExtract: async (n) => ({ description: n, category: "preference" }),
        },
      },
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    for (let i = 0; i < 3; i++) agent.dormant!.record("不 喜 欢", "user");
    const mineRes = (await handlers.get(IPC.DORMANT_MINE)?.({}, undefined)) as {
      proposals: Array<{ proposalId: string }>;
    };
    const id = mineRes.proposals[0]!.proposalId;

    const rejectRaw = await handlers.get(IPC.DORMANT_REJECT)?.({}, { proposalId: id });
    const rejectParsed = DormantDecisionResponseSchema.safeParse(rejectRaw);
    expect(rejectParsed.success).toBe(true);
    if (rejectParsed.success) {
      expect(rejectParsed.data.status).toBe("rejected");
      expect(rejectParsed.data.decidedAt).toBeTypeOf("number");
    }

    const persona = await handlers.get(IPC.DORMANT_PERSONA)?.({}, undefined);
    const personaParsed = DormantPersonaResponseSchema.safeParse(persona);
    expect(personaParsed.success).toBe(true);
    if (personaParsed.success) {
      expect(Object.keys(personaParsed.data.preferences).length).toBe(0);
      expect(personaParsed.data.meta.version).toBe(0);
    }
  });

  it("DORMANT_REVOKE：approve → revoke 后 persona 清空，proposal=revoked", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
      dormantOpts: {
        minerOpts: {
          ngramSize: 2,
          minFrequency: 2,
          minConfidence: 0.3,
          llmExtract: async (n) => ({ description: `偏好: ${n}`, category: "preference" }),
        },
      },
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    for (let i = 0; i < 4; i++) agent.dormant!.record("绿 茶", "user");
    const mineRes = (await handlers.get(IPC.DORMANT_MINE)?.({}, undefined)) as {
      proposals: Array<{ proposalId: string }>;
    };
    const id = mineRes.proposals[0]!.proposalId;
    const approveRes = (await handlers.get(IPC.DORMANT_APPROVE)?.({}, { proposalId: id })) as {
      status: string;
    };
    expect(approveRes.status).toBe("applied");

    const revokeRes = (await handlers.get(IPC.DORMANT_REVOKE)?.({}, { proposalId: id })) as {
      status?: string;
    };
    expect(revokeRes.status).toBe("revoked");

    const persona = (await handlers.get(IPC.DORMANT_PERSONA)?.({}, undefined)) as {
      preferences: Record<string, unknown>;
    };
    expect(Object.keys(persona.preferences).length).toBe(0);
  });

  it("DORMANT_REVOKE：未 applied / 不存在 → not_found_or_not_applied；未启用 → dormant_not_enabled", async () => {
    const h1 = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const agent1 = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent1, undefined, {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => h1.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2]);
    const notEnabled = (await h1.get(IPC.DORMANT_REVOKE)?.({}, { proposalId: "x" })) as {
      error?: string;
    };
    expect(notEnabled.error).toBe("dormant_not_enabled");

    const h2 = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const agent2 = await assembleDesktopAgent({ llmProvider: "mock", enableDormant: true });
    registerIpcHandlers(agent2, undefined, {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => h2.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2]);
    const ghost = (await h2.get(IPC.DORMANT_REVOKE)?.({}, { proposalId: "ghost" })) as {
      error?: string;
    };
    expect(ghost.error).toBe("not_found_or_not_applied");
  });

  it("APPROVE / REJECT 不存在 proposalId 时返回 not_found_or_already_decided", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      enableDormant: true,
    });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r1 = (await handlers.get(IPC.DORMANT_APPROVE)?.({}, { proposalId: "ghost" })) as {
      error?: string;
    };
    expect(r1.error).toBe("not_found_or_already_decided");

    const r2 = (await handlers.get(IPC.DORMANT_REJECT)?.({}, { proposalId: "ghost" })) as {
      error?: string;
    };
    expect(r2.error).toBe("not_found_or_already_decided");
  });

  it("DORMANT_PERSONA 未启用时返回 dormant_not_enabled", async () => {
    const handlers = new Map<string, (e: unknown, p?: unknown) => unknown>();
    const fakeIpc = {
      handle: (ch: string, cb: (e: unknown, p?: unknown) => unknown) => handlers.set(ch, cb),
      removeHandler: () => {},
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, fakeIpc);

    const r = (await handlers.get(IPC.DORMANT_PERSONA)?.({}, undefined)) as {
      error?: string;
    };
    expect(r.error).toBe("dormant_not_enabled");
  });

  // ---------- RFC-004 §8 工作区系统能力面 ----------

  it("WORKSPACE_INFO 暴露沙箱根 + 命令策略，通过 schema 校验", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ws-info-"));
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    const raw = await handlers.get(IPC.WORKSPACE_INFO)?.({}, undefined);
    const parsed = WorkspaceInfoSchema.safeParse(raw);
    expect(parsed.success).toBe(true);
    if (parsed.success) {
      expect(parsed.data.root).toBe(root);
      expect(parsed.data.enableCommands).toBe(false);
    }
  });

  it("WORKSPACE_WRITE → WORKSPACE_READ 在沙箱内往返", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ws-rw-"));
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    const wRaw = await handlers.get(IPC.WORKSPACE_WRITE)?.(
      {},
      { path: "notes/a.txt", content: "hello-ws" },
    );
    const wParsed = WorkspaceWriteResponseSchema.safeParse(wRaw);
    expect(wParsed.success).toBe(true);

    const rRaw = await handlers.get(IPC.WORKSPACE_READ)?.({}, { path: "notes/a.txt" });
    const rParsed = WorkspaceReadResponseSchema.safeParse(rRaw);
    expect(rParsed.success).toBe(true);
    if (rParsed.success) expect(rParsed.data.content).toBe("hello-ws");
  });

  it("WORKSPACE_READ 拒绝越界路径，返回 workspace_error", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ws-esc-"));
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    const r = (await handlers.get(IPC.WORKSPACE_READ)?.({}, { path: "../../etc/passwd" })) as {
      error?: string;
    };
    expect(r.error).toBe("workspace_error");
  });

  it("WORKSPACE_PICK_DIR：无 picker 返回 canceled；注入 picker 返回 root", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ws-pick-"));
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });

    const h1: Handlers = new Map();
    registerIpcHandlers(agent, undefined, makeFakeIpc(h1));
    const noPick = (await h1.get(IPC.WORKSPACE_PICK_DIR)?.({}, undefined)) as {
      canceled: boolean;
    };
    expect(noPick.canceled).toBe(true);

    const h2: Handlers = new Map();
    const deps: IpcDeps = { pickDirectory: async () => "C:/picked/dir" };
    registerIpcHandlers(agent, undefined, makeFakeIpc(h2), deps);
    const picked = (await h2.get(IPC.WORKSPACE_PICK_DIR)?.({}, undefined)) as {
      canceled: boolean;
      root?: string;
    };
    expect(picked.canceled).toBe(false);
    expect(picked.root).toBe("C:/picked/dir");
  });

  it("unregister removes every channel so re-registration never collides", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ipc-reregister-"));
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });
    const handlers = new Map<string, unknown>();
    const strictIpc = {
      handle: (ch: string, cb: unknown) => {
        if (handlers.has(ch)) throw new Error(`second handler for ${ch}`);
        handlers.set(ch, cb);
      },
      removeHandler: (ch: string) => {
        handlers.delete(ch);
      },
    } as unknown as Parameters<typeof registerIpcHandlers>[2];

    const first = registerIpcHandlers(agent, undefined, strictIpc);
    const count = handlers.size;
    expect(count).toBeGreaterThan(50);
    first.unregister();
    expect(handlers.size).toBe(0);

    const second = registerIpcHandlers(agent, undefined, strictIpc);
    expect(handlers.size).toBe(count);
    expect(handlers.has(IPC.CHAT)).toBe(true);
    expect(handlers.has(IPC.TASKPOOL_CHECKPOINTS)).toBe(true);
    expect(handlers.has(IPC.CONFIG_UPDATE)).toBe(true);
    second.unregister();
  });

  it("WORKSPACE_PICK_DIR：重载失败仍返回已选目录（不静默断链）", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ws-pick-fail-"));
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });
    const handlers: Handlers = new Map();
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      pickDirectory: async () => "C:/picked/dir",
      reloadAgent: async () => {
        throw new Error("reload boom");
      },
    });
    const picked = (await handlers.get(IPC.WORKSPACE_PICK_DIR)?.({}, undefined)) as {
      canceled: boolean;
      root?: string;
    };
    expect(picked.canceled).toBe(false);
    expect(picked.root).toBe("C:/picked/dir");
  });

  it("OLLAMA_CHECK/LAUNCH：无注入报未运行；启动成功且模型就绪时热重装 agent", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ollama-"));
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });

    const h1: Handlers = new Map();
    registerIpcHandlers(agent, undefined, makeFakeIpc(h1));
    const unavailable = (await h1.get(IPC.OLLAMA_CHECK)?.({}, undefined)) as {
      running: boolean;
    };
    expect(unavailable.running).toBe(false);

    const reloadAgent = vi.fn(async () => {});
    const h2: Handlers = new Map();
    registerIpcHandlers(agent, undefined, makeFakeIpc(h2), {
      launchOllama: async () => ({
        endpoint: "http://127.0.0.1:11434",
        embedModel: "nomic-embed-text",
        running: true,
        modelInstalled: true,
        launched: true,
      }),
      reloadAgent,
    });
    const launched = (await h2.get(IPC.OLLAMA_LAUNCH)?.({}, undefined)) as {
      running: boolean;
      launched?: boolean;
    };
    expect(launched.running).toBe(true);
    expect(launched.launched).toBe(true);
    expect(reloadAgent).toHaveBeenCalledTimes(1);
  });

  it("WORKSPACE_LIST / READ_BYTES / REVEAL stay inside the sandbox", async () => {
    const root = mkdtempSync(join(tmpdir(), "ointj-ws-list-"));
    const handlers: Handlers = new Map();
    const revealItem = vi.fn(async () => ({ ok: true }));
    const agent = await assembleDesktopAgent({ llmProvider: "mock", workspaceDir: root });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { revealItem });
    await handlers.get(IPC.WORKSPACE_WRITE)?.(
      {},
      { path: "artifacts/t/cover.png", content: "PNG" },
    );

    const listed = (await handlers.get(IPC.WORKSPACE_LIST)?.({}, undefined)) as {
      entries?: Array<{ path: string }>;
      error?: string;
    };
    expect(listed.entries?.map((entry) => entry.path)).toContain("artifacts/t/cover.png");

    const bytes = (await handlers.get(IPC.WORKSPACE_READ_BYTES)?.(
      {},
      { path: "artifacts/t/cover.png" },
    )) as { mimeType?: string; base64?: string };
    expect(bytes.mimeType).toBe("image/png");
    expect(Buffer.from(bytes.base64 ?? "", "base64").toString()).toBe("PNG");

    const revealed = (await handlers.get(IPC.WORKSPACE_REVEAL)?.({}, {})) as { ok?: boolean };
    expect(revealed.ok).toBe(true);
    expect(revealItem).toHaveBeenCalledOnce();

    const escaped = (await handlers.get(IPC.WORKSPACE_READ_BYTES)?.(
      {},
      { path: "../secret.png" },
    )) as { error?: string };
    expect(escaped.error).toBe("workspace_error");
    await agent.close();
    rmSync(root, { recursive: true, force: true });
  });

  // ---------- 应用配置面 ----------

  it("CONFIG_GET / CONFIG_UPDATE 经注入的 ConfigService 往返并落盘", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ointj-cfg-"));
    const cfgPath = join(dir, "config.json");
    const config = createConfigService(cfgPath);
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { config });

    const before = (await handlers.get(IPC.CONFIG_GET)?.({}, undefined)) as Record<string, unknown>;
    // hasSearchCredential 是 runtime 投影字段，即使无磁盘配置也会返回 false。
    expect(before).toEqual({ hasSearchCredential: false });

    const updated = (await handlers.get(IPC.CONFIG_UPDATE)?.(
      {},
      { retrievalMode: "hybrid", enableCommands: true },
    )) as { retrievalMode?: string; enableCommands?: boolean };
    expect(updated.retrievalMode).toBe("hybrid");
    expect(updated.enableCommands).toBe(true);

    // 落盘可被独立读回
    const onDisk = JSON.parse(readFileSync(cfgPath, "utf8")) as { retrievalMode?: string };
    expect(onDisk.retrievalMode).toBe("hybrid");

    const after = (await handlers.get(IPC.CONFIG_GET)?.({}, undefined)) as {
      retrievalMode?: string;
    };
    expect(after.retrievalMode).toBe("hybrid");
  });

  it("CONFIG_UPDATE 运行时项会热重装 agent，会话项不会", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ointj-cfg-reload-"));
    const config = createConfigService(join(dir, "config.json"));
    const handlers: Handlers = new Map();
    const reloadAgent = vi.fn(async () => {});
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { config, reloadAgent });

    await handlers.get(IPC.CONFIG_UPDATE)?.({}, { activeConversationId: "conv-1" });
    expect(reloadAgent).not.toHaveBeenCalled();

    await handlers.get(IPC.CONFIG_UPDATE)?.({}, { retrievalMode: "hybrid" });
    expect(reloadAgent).toHaveBeenCalledOnce();
  });

  it("CONFIG_UPDATE 拒绝非法补丁", async () => {
    const dir = mkdtempSync(join(tmpdir(), "ointj-cfg-bad-"));
    const config = createConfigService(join(dir, "config.json"));
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { config });

    const r = (await handlers.get(IPC.CONFIG_UPDATE)?.({}, { retrievalMode: "not-a-mode" })) as {
      error?: string;
    };
    expect(r.error).toBe("invalid_request");
  });

  it("APP_RESTART delegates to the graceful restart dependency", async () => {
    const handlers: Handlers = new Map();
    const restart = vi.fn(async () => {});
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { restart });

    await expect(handlers.get(IPC.APP_RESTART)?.({}, undefined)).resolves.toEqual({ ok: true });
    expect(restart).toHaveBeenCalledOnce();
  });

  it("APP_RESTART aborts in-flight chat before relaunching", async () => {
    const handlers: Handlers = new Map();
    const restart = vi.fn(async () => {});
    const hangingClient = {
      chat: vi.fn(
        async (_messages: unknown, opts?: { signal?: AbortSignal }): Promise<string> =>
          new Promise((_resolve, reject) => {
            opts?.signal?.addEventListener(
              "abort",
              () => reject(new DOMException("aborted", "AbortError")),
              { once: true },
            );
          }),
      ),
      visionChat: vi.fn(async () => "vision"),
      getStatus: () => ({
        provider: "glm",
        model: "glm-5.2",
        available: true,
        mode: "live" as const,
        status: "connected",
        visionSupported: false,
      }),
    };
    const modelRegistry = {
      list: () => [],
      resolve: vi.fn(async () => hangingClient),
      test: vi.fn(async () => ({ ok: true, provider: "glm", model: "glm-5.2" })),
      clear: vi.fn(),
    };
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), {
      restart,
      modelRegistry,
    });

    const chat = handlers.get(IPC.CHAT)?.(
      {},
      { query: "深入分析这个复杂系统", modelProfileId: "glm-5.2" },
    );
    await vi.waitFor(() => expect(hangingClient.chat).toHaveBeenCalled());
    await handlers.get(IPC.APP_RESTART)?.({}, undefined);

    await expect(chat).rejects.toThrow(/aborted|app_restarting/);
    expect(restart).toHaveBeenCalledOnce();
  });

  it("MODEL_PROFILES reports credential presence without exposing the key", async () => {
    const handlers: Handlers = new Map();
    const values = new Map<string, string>();
    const credentials = {
      has: (id: string) => values.has(id),
      get: (id: string) => values.get(id),
      set: (id: string, value: string) => void values.set(id, value),
      delete: (id: string) => values.delete(id),
    };
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers), { credentials });
    const key = "super-secret-key";

    await expect(
      handlers.get(IPC.MODEL_CREDENTIAL_SET)?.({}, { profileId: "kimi-k3", apiKey: key }),
    ).resolves.toEqual({ ok: true });
    const profiles = (await handlers.get(IPC.MODEL_PROFILES)?.({}, undefined)) as Array<{
      id: string;
      hasCredential: boolean;
    }>;
    expect(profiles.find((profile) => profile.id === "kimi-k3")?.hasCredential).toBe(true);
    expect(JSON.stringify(profiles)).not.toContain(key);
  });

  // ---------- 技能自学习 Phase 2：审批 IPC 契约 ----------

  it("技能自学习 IPC 未启用时统一返回 skills_learning_not_enabled", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    for (const ch of [
      IPC.SKILLS_DISTILL,
      IPC.SKILLS_LIST,
      IPC.SKILLS_APPROVE,
      IPC.SKILLS_REJECT,
      IPC.SKILLS_REVOKE,
      IPC.SKILLS_ACTIVE,
    ]) {
      const r = (await handlers.get(ch)?.({}, { proposalId: "x" })) as { error?: string };
      expect(r.error).toBe("skills_learning_not_enabled");
    }
    const catalog = SkillCatalogResponseSchema.safeParse(
      await handlers.get(IPC.SKILLS_CATALOG)?.({}, undefined),
    );
    expect(catalog.success).toBe(true);
    if (catalog.success) {
      expect(catalog.data.enabled).toBe(false);
      expect(catalog.data.total).toBe(0);
    }
    await agent.close();
  });

  it("注册了所有 skill channel", async () => {
    const handle = vi.fn();
    const removeHandler = vi.fn();
    const fakeIpc = { handle, removeHandler } as unknown as Parameters<
      typeof registerIpcHandlers
    >[2];
    const agent = await assembleDesktopAgent({ llmProvider: "mock", enableSkillLearning: true });
    const reg = registerIpcHandlers(agent, undefined, fakeIpc);
    const channels = handle.mock.calls.map((c) => c[0] as string);
    expect(channels).toContain(IPC.SKILLS_DISTILL);
    expect(channels).toContain(IPC.SKILLS_LIST);
    expect(channels).toContain(IPC.SKILLS_APPROVE);
    expect(channels).toContain(IPC.SKILLS_REJECT);
    expect(channels).toContain(IPC.SKILLS_REVOKE);
    expect(channels).toContain(IPC.SKILLS_ACTIVE);
    expect(channels).toContain(IPC.SKILLS_CATALOG);
    reg.unregister();
    await agent.close();
  });

  it("技能完整链路：成功轨迹 → distill → list → approve → active + status.skills", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock", enableSkillLearning: true });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    // 直接喂成功轨迹（默认 minSamplesToDistill=3，taskType 缺省聚成 general 簇）。
    for (const q of [
      "review my python function for bugs",
      "review this java function for bugs",
      "review the typescript function for correctness",
    ]) {
      agent.skillLearning!.recordOutcome(q, undefined, "completed", {
        finalAnswer: "done",
        toolsUsed: ["read_file"],
      });
    }

    const distillRaw = await handlers.get(IPC.SKILLS_DISTILL)?.({}, undefined);
    const distillParsed = SkillDistillResponseSchema.safeParse(distillRaw);
    expect(distillParsed.success).toBe(true);
    if (!distillParsed.success) return;
    expect(distillParsed.data.produced).toBeGreaterThan(0);

    const listRaw = await handlers.get(IPC.SKILLS_LIST)?.({}, { status: "pending" });
    const listParsed = SkillListResponseSchema.safeParse(listRaw);
    expect(listParsed.success).toBe(true);
    if (!listParsed.success) return;
    expect(listParsed.data.total).toBeGreaterThan(0);
    const first = listParsed.data.proposals[0]!;
    expect(first.evidence.count).toBeGreaterThan(0);

    const approveRaw = await handlers.get(IPC.SKILLS_APPROVE)?.(
      {},
      { proposalId: first.proposalId },
    );
    const approveParsed = SkillDecisionResponseSchema.safeParse(approveRaw);
    expect(approveParsed.success).toBe(true);
    if (approveParsed.success) expect(approveParsed.data.status).toBe("approved");

    const activeRaw = await handlers.get(IPC.SKILLS_ACTIVE)?.({}, undefined);
    const activeParsed = SkillActiveResponseSchema.safeParse(activeRaw);
    expect(activeParsed.success).toBe(true);
    if (activeParsed.success) {
      expect(activeParsed.data.total).toBeGreaterThan(0);
      expect(activeParsed.data.skills[0]!.id).toBe(first.skillId);
    }

    // status.skills 反映生效技能数，且通过全字段 schema 校验。
    const statusRaw = await handlers.get(IPC.STATUS)?.({}, undefined);
    const statusParsed = StatusResponseSchema.safeParse(statusRaw);
    expect(statusParsed.success).toBe(true);
    if (statusParsed.success) {
      expect(statusParsed.data.skills?.enabled).toBe(true);
      expect(statusParsed.data.skills?.learning).toBe(true);
      expect(statusParsed.data.skills?.catalogSize).toBeGreaterThan(0);
      expect(statusParsed.data.skills?.activeSkills).toBeGreaterThan(0);
    }

    await agent.close();
  });

  it("SKILLS_CATALOG lists authored packs when skills are on and learning is off", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock", enableSkills: true });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    const catalogParsed = SkillCatalogResponseSchema.safeParse(
      await handlers.get(IPC.SKILLS_CATALOG)?.({}, undefined),
    );
    expect(catalogParsed.success).toBe(true);
    if (catalogParsed.success) {
      expect(catalogParsed.data.enabled).toBe(true);
      expect(catalogParsed.data.learning).toBe(false);
      expect(catalogParsed.data.total).toBeGreaterThan(0);
      expect(catalogParsed.data.skills.some((s) => s.id === "planning")).toBe(true);
      expect(catalogParsed.data.skills.every((s) => s.origin === "authored")).toBe(true);
    }

    const statusParsed = StatusResponseSchema.safeParse(
      await handlers.get(IPC.STATUS)?.({}, undefined),
    );
    expect(statusParsed.success).toBe(true);
    if (statusParsed.success) {
      expect(statusParsed.data.skills?.enabled).toBe(true);
      expect(statusParsed.data.skills?.learning).toBe(false);
      expect(statusParsed.data.skills?.catalogSize).toBeGreaterThan(0);
    }
    await agent.close();
  });

  it("SKILLS_APPROVE 不存在 proposalId 返回 not_found_or_already_decided", async () => {
    const handlers: Handlers = new Map();
    const agent = await assembleDesktopAgent({ llmProvider: "mock", enableSkillLearning: true });
    registerIpcHandlers(agent, undefined, makeFakeIpc(handlers));

    const r = (await handlers.get(IPC.SKILLS_APPROVE)?.({}, { proposalId: "ghost" })) as {
      error?: string;
    };
    expect(r.error).toBe("not_found_or_already_decided");
    await agent.close();
  });

  it("注册了所有 workspace + config channel", async () => {
    const handle = vi.fn();
    const removeHandler = vi.fn();
    const fakeIpc = { handle, removeHandler } as unknown as Parameters<
      typeof registerIpcHandlers
    >[2];
    const agent = await assembleDesktopAgent({ llmProvider: "mock" });
    const reg = registerIpcHandlers(agent, undefined, fakeIpc);
    const channels = handle.mock.calls.map((c) => c[0] as string);
    expect(channels).toContain(IPC.WORKSPACE_READ);
    expect(channels).toContain(IPC.WORKSPACE_WRITE);
    expect(channels).toContain(IPC.WORKSPACE_INFO);
    expect(channels).toContain(IPC.WORKSPACE_PICK_DIR);
    expect(channels).toContain(IPC.WORKSPACE_LIST);
    expect(channels).toContain(IPC.WORKSPACE_READ_BYTES);
    expect(channels).toContain(IPC.WORKSPACE_REVEAL);
    expect(channels).toContain(IPC.CONFIG_GET);
    expect(channels).toContain(IPC.CONFIG_UPDATE);
    reg.unregister();
  });
});
