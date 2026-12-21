import { describe, expect, it, vi } from "vitest";
import {
  type ChatMessage,
  DEFAULT_REACT_CONFIG,
  HookBus,
  type HookLogger,
  type LlmClient,
  type ReactConfig,
  ReactStateMachine,
  type ToolCallResult,
  type ToolDescriptor,
  __test__,
  queryRequestsFileWrite,
} from "../src/index.js";

it("distinguishes reading an input file from producing an output file", () => {
  expect(queryRequestsFileWrite("读取 package.json 并说出包名")).toBe(false);
  expect(queryRequestsFileWrite("Review the existing README.md")).toBe(false);
  expect(queryRequestsFileWrite("读取 package.json，再写入 details.md")).toBe(true);
  expect(queryRequestsFileWrite("Read source.txt and save report.md")).toBe(true);
  expect(queryRequestsFileWrite("两张海报排队打印。请写出先打印的那张。")).toBe(false);
  expect(queryRequestsFileWrite("比较两份 PPT 并回答问题")).toBe(false);
  expect(queryRequestsFileWrite("分析原始数据，做一份销售表格")).toBe(true);
  expect(queryRequestsFileWrite("分析原始数据并输出 result.md")).toBe(true);
  expect(queryRequestsFileWrite("请解释设计理念并绘制海报")).toBe(true);
});

const silentLogger: HookLogger = { warn: () => {}, error: () => {} };

const makeLlm = (responses: string[]): LlmClient => {
  let i = 0;
  return {
    async chat() {
      const r = responses[i] ?? responses.at(-1) ?? "FINAL: done";
      i++;
      return r;
    },
    async visionChat() {
      return makeLlm(responses).chat([], {});
    },
    getStatus() {
      return {
        provider: "test",
        model: "mock",
        available: true,
        mode: "live",
        status: "connected",
        visionSupported: false,
      };
    },
  };
};

const makeToolRunner = (impl: Record<string, (params: unknown) => unknown>) => {
  return async (name: string, params: Record<string, unknown>): Promise<ToolCallResult> => {
    if (!(name in impl)) {
      return {
        toolName: name,
        success: false,
        error: `unknown tool: ${name}`,
        durationMs: 0,
        traceId: "",
        callId: "c1",
      };
    }
    try {
      const out = impl[name]!(params);
      return {
        toolName: name,
        success: true,
        output: out,
        durationMs: 1,
        traceId: "",
        callId: `c-${name}`,
      };
    } catch (err) {
      return {
        toolName: name,
        success: false,
        error: (err as Error).message,
        durationMs: 1,
        traceId: "",
        callId: `c-${name}-err`,
      };
    }
  };
};

const tools: ToolDescriptor[] = [
  {
    name: "search",
    description: "搜索",
    inputSchema: { query: "string" },
    outputSchema: {},
    permissions: ["network.read"],
    timeoutS: 30,
    idempotent: true,
    errorSemantics: "retry",
  },
  {
    name: "calc",
    description: "计算",
    inputSchema: { a: "number", b: "number" },
    outputSchema: {},
    permissions: [],
    timeoutS: 30,
    idempotent: true,
    errorSemantics: "fail_fast",
  },
];

describe("__test__.parseLlmThought", () => {
  const { parseLlmThought } = __test__;

  it("parses Action + Action-Input", () => {
    const r = parseLlmThought(
      `Thought: 我要查一下 cat\nAction: search\nAction-Input: {"query": "cat"}`,
    );
    expect(r.isFinal).toBe(false);
    expect(r.action?.tool).toBe("search");
    expect(r.action?.params).toEqual({ query: "cat" });
  });

  it("normalizes pseudo-native tool_call markup into an action", () => {
    const r = parseLlmThought(
      `<tool_calls:6124c78e><tool_call:6124c78e>search({"query": "贵州自驾"})</tool_call:6124c78e></tool_calls:6124c78e>`,
    );
    expect(r.isFinal).toBe(false);
    expect(r.action).toEqual({ tool: "search", params: { query: "贵州自驾" } });
  });

  it("rejects unparseable tool_call markup instead of treating it as final", () => {
    const r = parseLlmThought(`<tool_call>search(不是JSON</tool_call>`);
    expect(r.isFinal).toBe(false);
    expect(r.parseError).toBeTruthy();
  });

  it("normalizes a bare JSON tool call into an action", () => {
    const r = parseLlmThought(`{"tool": "search", "params": {"query": "x"}}`);
    expect(r.isFinal).toBe(false);
    expect(r.action).toEqual({ tool: "search", params: { query: "x" } });
  });

  it("parses case-insensitive ReAct markers from small models", () => {
    const r = parseLlmThought(
      'Thought: 查证\nACTION: search\nAction-Input: {"query":"Node.js LTS"}',
    );
    expect(r.isFinal).toBe(false);
    expect(r.action).toEqual({ tool: "search", params: { query: "Node.js LTS" } });
  });

  it("parses FINAL marker", () => {
    const r = parseLlmThought(`Thought: 我已知道答案\nFINAL: 42`);
    expect(r.isFinal).toBe(true);
    expect(r.finalAnswer).toBe("42");
  });

  it("rejects internal protocol markers leaked into FINAL", () => {
    const r = parseLlmThought(
      "Thought: done\nFINAL: 4\n\nThought: verify\nAction: search\nAction-Input: {}",
    );
    expect(r.isFinal).toBe(false);
    expect(r.parseError).toContain("混入");
  });

  it("rejects empty model output instead of implicit final", () => {
    const r = parseLlmThought("   ");
    expect(r.isFinal).toBe(false);
    expect(r.parseError).toContain("空内容");
  });

  it("treats free text without markers as implicit final", () => {
    const r = parseLlmThought("just a thought without structure");
    expect(r.isFinal).toBe(true);
  });

  it("removes a lone Thought marker from implicit final output", () => {
    const r = parseLlmThought("Thought: 面向用户的答案");
    expect(r.isFinal).toBe(true);
    expect(r.finalAnswer).toBe("面向用户的答案");
  });

  it("reports parse error on malformed JSON", () => {
    const r = parseLlmThought(`Thought: x\nAction: search\nAction-Input: {bad json}`);
    expect(r.parseError).toBeDefined();
  });
});

describe("ReactStateMachine.run", () => {
  const baseConfig: ReactConfig = {
    ...DEFAULT_REACT_CONFIG,
    maxIterations: 6,
  };

  it("happy path: tool call → observation → final", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const llm = makeLlm([
      `Thought: I need to search for cats\nAction: search\nAction-Input: {"query":"cat"}`,
      `Thought: Got it.\nFINAL: 猫是一种家养动物`,
    ]);
    const runner = makeToolRunner({
      search: () => "cats are felines",
    });
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm,
      toolRunner: runner,
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "what is a cat?" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "you are helpful",
    });
    expect(out.status).toBe("ok");
    expect(out.finalAnswer).toContain("家养");
    expect(out.iterations).toBe(2);
    const actions = out.trajectory.filter((t) => t.state.type === "action");
    expect(actions).toHaveLength(1);
  });

  it("tool timeout is recoverable: loop continues and can finish offline", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const llm = makeLlm([
      `Thought: 先查证\nAction: search\nAction-Input: {"query":"贵州门票"}`,
      `Thought: 搜索不可用，改用已有知识作答并说明\nFINAL: 离线版计划（未联网查证）`,
    ]);
    const runner = makeToolRunner({
      search: () => {
        throw new Error("[TIMEOUT] 工具 search 调用超时 (60000ms)");
      },
    });
    const sm = new ReactStateMachine({ config: baseConfig, hooks, llm, toolRunner: runner });
    const out = await sm.run({
      messages: [{ role: "user", content: "做计划" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "you are helpful",
    });
    expect(out.status).toBe("ok");
    expect(out.finalAnswer).toContain("离线版计划");
  });

  it("emits react.* hooks in order", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const events: string[] = [];
    hooks.on("react.beforeThought", () => void events.push("beforeThought"));
    hooks.on("react.afterThought", () => void events.push("afterThought"));
    hooks.on("react.beforeAction", () => void events.push("beforeAction"));
    hooks.on("react.afterAction", () => void events.push("afterAction"));
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm: makeLlm([
        `Thought: x\nAction: search\nAction-Input: {"query":"a"}`,
        `Thought: done\nFINAL: ok`,
      ]),
      toolRunner: makeToolRunner({ search: () => "result" }),
    });
    await sm.run({
      messages: [{ role: "user", content: "x" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(events.slice(0, 4)).toEqual([
      "beforeThought",
      "afterThought",
      "beforeAction",
      "afterAction",
    ]);
  });

  it("explicitFinal stop emits onStopCondition", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const stop = vi.fn();
    hooks.on("react.onStopCondition", (ctx) => {
      stop(ctx.payload.kind);
    });
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm: makeLlm([`Thought: easy\nFINAL: 42`]),
      toolRunner: makeToolRunner({}),
    });
    await sm.run({
      messages: [{ role: "user", content: "answer" }],
      availableTools: [],
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(stop).toHaveBeenCalledWith("explicitFinal");
  });

  it("duplicateToolCall stop kicks in", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const llm = makeLlm([
      `Thought: try\nAction: search\nAction-Input: {"q":"x"}`,
      `Thought: again\nAction: search\nAction-Input: {"q":"x"}`,
      `Thought: still\nAction: search\nAction-Input: {"q":"x"}`,
    ]);
    const stop = vi.fn();
    hooks.on("react.onStopCondition", (ctx) => stop(ctx.payload.kind));
    const sm = new ReactStateMachine({
      config: { ...baseConfig, maxIterations: 5 },
      hooks,
      llm,
      toolRunner: makeToolRunner({ search: () => "same result" }),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "loop?" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("duplicate_loop");
    expect(stop).toHaveBeenCalledWith("duplicateToolCall");
  });

  it("failFast does not stop on command allowlist denials", async () => {
    const extraTools: ToolDescriptor[] = [
      ...tools,
      {
        name: "execute_command",
        description: "cmd",
        inputSchema: { command: "string" },
        outputSchema: {},
        permissions: ["system.execute"],
        timeoutS: 30,
        idempotent: false,
        errorSemantics: "fail_fast",
      },
      {
        name: "write_file",
        description: "write",
        inputSchema: { path: "string", content: "string" },
        outputSchema: {},
        permissions: ["filesystem.write"],
        timeoutS: 30,
        idempotent: false,
        errorSemantics: "fail_fast",
      },
    ];
    const hooks = new HookBus({ logger: silentLogger });
    const sm = new ReactStateMachine({
      config: { ...baseConfig, maxIterations: 5 },
      hooks,
      llm: makeLlm([
        `Thought: check python\nAction: execute_command\nAction-Input: {"command":"python"}`,
        `Thought: write svg\nAction: write_file\nAction-Input: {"path":"cover.svg","content":"<svg/>"}`,
        `Thought: done\nFINAL: 已写入 cover.svg`,
      ]),
      toolRunner: makeToolRunner({
        execute_command: () => {
          throw new Error("命令 'python' 不在白名单内（allowedCommands=[]）");
        },
        write_file: () => ({ path: "cover.svg", bytesWritten: 6 }),
      }),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "生成封面图" }],
      availableTools: extraTools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("ok");
    expect(out.finalAnswer).toContain("cover.svg");
  });

  it("failFast stops on tool error", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm: makeLlm([`Thought: test\nAction: calc\nAction-Input: {"a":1}`]),
      toolRunner: makeToolRunner({
        calc: () => {
          throw new Error("fatal");
        },
      }),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "do it" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("fail_fast");
    expect(out.failedTool?.tool).toBe("calc");
  });

  it("max_iter stop when budget runs out", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const sm = new ReactStateMachine({
      config: { ...baseConfig, maxIterations: 2 },
      hooks,
      llm: makeLlm([
        `Thought: try1\nAction: search\nAction-Input: {"q":"a"}`,
        `Thought: try2\nAction: search\nAction-Input: {"q":"b"}`,
      ]),
      toolRunner: makeToolRunner({ search: () => "ok" }),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "x" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("max_iter");
    expect(out.iterations).toBe(2);
    expect(out.finalAnswer).toContain("try");
  });

  it("recovers from parse error by re-prompting", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm: makeLlm([
        `Thought: x\nAction: search\nAction-Input: {malformed`,
        `Thought: retry properly\nFINAL: 答案`,
      ]),
      toolRunner: makeToolRunner({}),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "x" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("ok");
    expect(out.finalAnswer).toBe("答案");
  });

  it("recovers when FINAL leaks internal protocol markers", async () => {
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm: makeLlm([
        "Thought: done\nFINAL: 4\nThought: verify\nAction: search",
        "Thought: corrected\nFINAL: 2+2=4，且 4>3，所以满足要求。",
      ]),
      toolRunner: makeToolRunner({}),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "列出 2+2 的结果并确认是否大于 3" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("ok");
    expect(out.finalAnswer).toBe("2+2=4，且 4>3，所以满足要求。");
    expect(out.iterations).toBe(2);
  });

  it("hook can mutate action params via beforeAction.replace", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    hooks.on(
      "react.beforeAction",
      (ctx) => {
        ctx.replace({
          ...ctx.payload,
          params: { ...(ctx.payload.params as object), modified: true },
        });
      },
      { priority: 100 },
    );
    let captured: Record<string, unknown> = {};
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm: makeLlm([
        `Thought: t\nAction: search\nAction-Input: {"q":"a"}`,
        `Thought: done\nFINAL: x`,
      ]),
      toolRunner: async (name, params) => {
        captured = params;
        return {
          toolName: name,
          success: true,
          output: "ok",
          durationMs: 0,
          traceId: "",
          callId: "c",
        };
      },
    });
    await sm.run({
      messages: [{ role: "user", content: "x" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(captured["modified"]).toBe(true);
  });

  it("emits event.ASSISTANT_DELTA after parseLlmThought", async () => {
    const hooks = new HookBus({ logger: silentLogger });
    const deltas: Array<{ text: string; channel: string; step: number }> = [];
    hooks.on("event.ASSISTANT_DELTA", (ctx) => {
      deltas.push({
        text: ctx.payload.text,
        channel: ctx.payload.channel,
        step: ctx.payload.step,
      });
    });
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks,
      llm: makeLlm(["Thought: 结论\nFINAL: 完成"]),
      toolRunner: makeToolRunner({}),
    });
    await sm.run({
      messages: [{ role: "user", content: "hi" }],
      availableTools: tools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(deltas).toEqual([{ text: "完成", channel: "answer", step: 1 }]);
  });

  it("runSingle removes leaked ReAct scaffolding", async () => {
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm: makeLlm(["Thought: 直接答案"]),
      toolRunner: makeToolRunner({}),
    });
    const out = await sm.runSingle({
      messages: [{ role: "user", content: "answer" }],
      availableTools: [],
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.finalAnswer).toBe("直接答案");
  });

  it.each(["run", "runSingle"] as const)(
    "%s propagates cancellation into an in-flight LLM call",
    async (method) => {
      const controller = new AbortController();
      let receivedSignal: AbortSignal | undefined;
      let markStarted!: () => void;
      const started = new Promise<void>((resolve) => {
        markStarted = resolve;
      });
      const llm: LlmClient = {
        chat: async (_messages, opts) => {
          receivedSignal = opts?.signal;
          markStarted();
          return await new Promise<string>((_resolve, reject) => {
            opts?.signal?.addEventListener("abort", () => reject(opts.signal?.reason), {
              once: true,
            });
          });
        },
        visionChat: async () => "unused",
        getStatus: () => ({
          provider: "test",
          model: "test",
          available: true,
          mode: "live",
          status: "connected",
          visionSupported: false,
        }),
      };
      const sm = new ReactStateMachine({
        config: baseConfig,
        hooks: new HookBus({ logger: silentLogger }),
        llm,
        toolRunner: makeToolRunner({}),
      });
      const pending = sm[method](
        {
          messages: [{ role: "user", content: "cancel me" }],
          availableTools: tools,
          taoIteration: 1,
          systemPrompt: "",
        },
        { signal: controller.signal },
      );

      await started;
      controller.abort(new Error("cancelled in flight"));

      await expect(pending).rejects.toThrow("cancelled in flight");
      expect(receivedSignal).toBe(controller.signal);
    },
  );
});

describe("RFC-012 overflow recovery", () => {
  const baseConfig: ReactConfig = { ...DEFAULT_REACT_CONFIG, maxIterations: 6 };
  const overflowError = () =>
    new Error(
      "This model's maximum context length is 8192 tokens, your messages resulted in 9000 tokens",
    );

  const makeOverflowLlm = (
    failures: number,
    then: string,
  ): { llm: LlmClient; calls: ChatMessage[][] } => {
    const calls: ChatMessage[][] = [];
    let n = 0;
    const llm: LlmClient = {
      async chat(messages) {
        calls.push([...messages]);
        n++;
        if (n <= failures) throw overflowError();
        return then;
      },
      async visionChat() {
        return then;
      },
      getStatus() {
        return {
          provider: "test",
          model: "mock",
          available: true,
          mode: "live",
          status: "connected",
          visionSupported: false,
        };
      },
    };
    return { llm, calls };
  };

  const historyMessages: ChatMessage[] = [
    { role: "user", content: "旧问题1" },
    { role: "assistant", content: "旧回答1" },
    { role: "user", content: "当前问题" },
  ];

  it("replaces the history segment via callback and retries once", async () => {
    const { llm, calls } = makeOverflowLlm(1, "Thought: ok\nFINAL: 恢复成功");
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm,
      toolRunner: makeToolRunner({}),
    });
    const seen: readonly ChatMessage[][] = [];
    const out = await sm.run(
      { messages: historyMessages, availableTools: [], taoIteration: 1, systemPrompt: "" },
      {
        onContextOverflow: async (history) => {
          seen.push(history);
          return [{ role: "user", content: "[历史摘要] 要点" }];
        },
      },
    );
    expect(out.finalAnswer).toBe("恢复成功");
    // Callback receives history without the trailing current query.
    expect(seen[0]?.map((m) => m.content)).toEqual(["旧问题1", "旧回答1"]);
    // Second call: system + summary + current query (old history gone).
    const second = calls[1]!.map((m) => m.content as string);
    expect(second.some((c) => c.includes("[历史摘要]"))).toBe(true);
    expect(second).toContain("当前问题");
    expect(second).not.toContain("旧问题1");
  });

  it("rethrows when the callback gives up, and on a second overflow", async () => {
    const { llm } = makeOverflowLlm(1, "unused");
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm,
      toolRunner: makeToolRunner({}),
    });
    await expect(
      sm.run(
        { messages: historyMessages, availableTools: [], taoIteration: 1, systemPrompt: "" },
        { onContextOverflow: async () => undefined },
      ),
    ).rejects.toThrow(/maximum context length/);

    const always = makeOverflowLlm(99, "unused");
    const sm2 = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm: always.llm,
      toolRunner: makeToolRunner({}),
    });
    await expect(
      sm2.run(
        { messages: historyMessages, availableTools: [], taoIteration: 1, systemPrompt: "" },
        { onContextOverflow: async () => [{ role: "user", content: "摘要" }] },
      ),
    ).rejects.toThrow(/maximum context length/);
    expect(always.calls.length).toBe(2); // original + exactly one retry
  });

  it("P0-1: blocks FINAL when file write was claimed but write_file never ran (7-1 shape)", async () => {
    const writeTools: ToolDescriptor[] = [
      {
        name: "write_file",
        description: "write",
        inputSchema: { path: "string", content: "string" },
        outputSchema: {},
        permissions: ["filesystem.write"],
        timeoutS: 30,
        idempotent: false,
        errorSemantics: "fail_fast",
      },
    ];
    const llm = makeLlm([
      "Thought: 已分别写入\nFINAL: 已分别写入 a.md 和 b.md",
      "Thought: 已分别写入\nFINAL: 已分别写入 a.md 和 b.md",
      "Thought: 已分别写入\nFINAL: 已分别写入 a.md 和 b.md",
    ]);
    const sm = new ReactStateMachine({
      config: { ...baseConfig, maxIterations: 3 },
      hooks: new HookBus({ logger: silentLogger }),
      llm,
      toolRunner: makeToolRunner({}),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "请分别写入 a.md 和 b.md" }],
      availableTools: writeTools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).not.toBe("ok");
    expect(out.finalAnswer).toContain("执行一致性");
    expect(out.trajectory.every((e) => e.state.type !== "final")).toBe(true);
  });

  it("P0-1: allows FINAL after a successful write_file", async () => {
    const writeTools: ToolDescriptor[] = [
      {
        name: "write_file",
        description: "write",
        inputSchema: { path: "string", content: "string" },
        outputSchema: {},
        permissions: ["filesystem.write"],
        timeoutS: 30,
        idempotent: false,
        errorSemantics: "fail_fast",
      },
    ];
    const sm = new ReactStateMachine({
      config: { ...baseConfig, maxIterations: 4 },
      hooks: new HookBus({ logger: silentLogger }),
      llm: makeLlm([
        `Thought: write\nAction: write_file\nAction-Input: {"path":"a.md","content":"hi"}`,
        "Thought: done\nFINAL: 已写入 a.md",
      ]),
      toolRunner: makeToolRunner({
        write_file: () => ({ path: "a.md", bytesWritten: 2 }),
      }),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "请写入 a.md" }],
      availableTools: writeTools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).toBe("ok");
    expect(out.finalAnswer).toContain("a.md");
  });

  it("does not invoke the callback for non-overflow errors", async () => {
    const llm: LlmClient = {
      async chat() {
        throw new Error("provider 500 boom");
      },
      async visionChat() {
        return "";
      },
      getStatus() {
        return {
          provider: "test",
          model: "mock",
          available: true,
          mode: "live",
          status: "connected",
          visionSupported: false,
        };
      },
    };
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm,
      toolRunner: makeToolRunner({}),
    });
    const callback = vi.fn(async () => [{ role: "user" as const, content: "摘要" }]);
    await expect(
      sm.run(
        { messages: historyMessages, availableTools: [], taoIteration: 1, systemPrompt: "" },
        { onContextOverflow: callback },
      ),
    ).rejects.toThrow("provider 500 boom");
    expect(callback).not.toHaveBeenCalled();
  });
});
