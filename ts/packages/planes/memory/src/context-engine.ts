import {
  type ChatMessage,
  type ContextBudget,
  type ContextWindowSnapshot,
  type EmbeddingProvider,
  type HookBus,
  type MemoryFragment,
  type ShadedFragment,
  type ShaderConfig,
  type Summarizer,
  type TaskTypeType,
  estimateTokens,
} from "@openintj/core";
import { type ContextCandidates, contextMatch, contextQueryVector } from "./context-retrieval.js";
import { MemoryRetriever, type RankedMemory } from "./retriever.js";
import { type MemoryScope, isFragmentVisibleToScope } from "./scope.js";
import { ShaderPipeline } from "./shader/pipeline.js";
import type { MemoryStore } from "./store.js";
import { isCurrentlyValid } from "./validity.js";

export interface ContextEngineOpts {
  store: MemoryStore;
  shaderConfig?: Partial<ShaderConfig>;
  budget?: Partial<ContextBudget>;
  summarize?: Summarizer;
  hooks?: HookBus;
  clock?: () => number;
  /** 注入 retriever（默认基于 store + shaderConfig 自建）。 */
  retriever?: MemoryRetriever;
  /** 注入 embedder（默认用 store.embedder）。 */
  embedder?: EmbeddingProvider;
  /**
   * 可选候选召回器（A1.3 opt-in）：提供后 build() 用它替代默认 MemoryRetriever 做召回，
   * 返回 RankedMemory[] 后仍走原 ShaderPipeline。用于把 session 级 HybridRetriever 接进主循环。
   * 默认 undefined → 行为零变化。
   */
  candidateRetrieve?: ContextCandidates;
  /** Explicit fixed cosine floor. Overrides adaptive multilingual-e5-small selection. */
  minSemanticSimilarity?: number;
}

export interface BuildContextInput {
  query: string;
  history: ChatMessage[];
  taskType: TaskTypeType;
  systemPrompt: string;
  /** 由调用方提供的检索 topK；不提供则用 shaderConfig.maxFragmentsPerQuery。 */
  topK?: number;
  traceId?: string;
  /** RFC-021 F04: verified read scope; invisible memories never enter the prompt. */
  scope?: MemoryScope;
  /**
   * F10：本次注入的使用事件 id（run/turn 级）。同一 id 重复 build 不重复记使用；
   * 不传则不记使用（retrieval 本身永远不算使用）。
   */
  usageEventId?: string;
}

/**
 * ContextEngine —— 上下文窗口构建器
 *
 * 流程：
 *  1) 用 MemoryRetriever 拉相关记忆 (RankedMemory[])
 *  2) ShaderPipeline.process(...) → ShadedFragment[]
 *  3) 注入到 system prompt 后 + history 拼接成最终 messages
 *  4) 检查总 token 是否超 budget；若超则触发 emit('event.CONTEXT_COMPACTED')
 */
export class ContextEngine {
  readonly store: MemoryStore;
  readonly retriever: MemoryRetriever;
  readonly pipeline: ShaderPipeline;
  private readonly hooks?: HookBus;
  private readonly clock: () => number;
  private readonly candidateRetrieve?: ContextEngineOpts["candidateRetrieve"];
  private readonly minSemanticSimilarity: number;
  private readonly adaptiveE5: boolean;
  // Planning and execution share one run object. Cache only the query vector,
  // so deletions, expiry and changes to visibility are checked on every read.
  private readonly queryVectors = new WeakMap<
    MemoryScope,
    { query: string; vector: readonly number[] }
  >();
  /** F10：已记过使用的 usageEventId 集合（同事件重复 build 幂等）。 */
  private readonly recordedUsageEvents = new Set<string>();

  constructor(opts: ContextEngineOpts) {
    this.store = opts.store;
    this.clock = opts.clock ?? (() => Date.now() / 1000);
    const retrieverOpts: { clock?: () => number; embedder?: EmbeddingProvider } = {};
    if (opts.clock !== undefined) retrieverOpts.clock = opts.clock;
    if (opts.embedder !== undefined) retrieverOpts.embedder = opts.embedder;
    this.retriever =
      opts.retriever ?? new MemoryRetriever(opts.store, opts.shaderConfig, retrieverOpts);
    // E5 cosine values cluster much higher than MiniLM. These are initial
    // admission thresholds, independent of ranking weights or importance.
    this.minSemanticSimilarity =
      opts.minSemanticSimilarity ??
      (/multilingual-e5/i.test(this.retriever.embedder.name) ? 0.87 : 0.45);
    this.adaptiveE5 =
      opts.minSemanticSimilarity === undefined &&
      /multilingual-e5-small$/i.test(this.retriever.embedder.name);
    if (opts.candidateRetrieve !== undefined) this.candidateRetrieve = opts.candidateRetrieve;
    const pipeOpts: ConstructorParameters<typeof ShaderPipeline>[0] = {};
    if (opts.shaderConfig !== undefined) pipeOpts.config = opts.shaderConfig;
    if (opts.budget !== undefined) pipeOpts.budget = opts.budget;
    if (opts.summarize !== undefined) pipeOpts.summarize = opts.summarize;
    if (opts.hooks !== undefined) pipeOpts.hooks = opts.hooks;
    if (opts.clock !== undefined) pipeOpts.clock = opts.clock;
    this.pipeline = new ShaderPipeline(pipeOpts);
    if (opts.hooks !== undefined) this.hooks = opts.hooks;
  }

  /** Select evidence before a plan or prompt, without changing usage or budget. */
  async selectMemories(
    input: Pick<BuildContextInput, "query" | "taskType" | "topK" | "scope">,
    include?: (fragment: MemoryFragment) => boolean,
  ): Promise<RankedMemory[]> {
    const topK = Math.trunc(input.topK ?? this.pipeline.config.maxFragmentsPerQuery);
    if (!(topK > 0) || !input.query.trim() || (!this.candidateRetrieve && !this.store.totalCount)) {
      return [];
    }
    const cached = input.scope && this.queryVectors.get(input.scope);
    const queryEmbedding =
      cached?.query === input.query
        ? cached.vector
        : await contextQueryVector(this.retriever.embedder, input.query);
    // A provider outage should degrade both phases of this run without
    // repeating a timeout. A new run has a fresh scope object and can retry.
    if (input.scope && queryEmbedding !== cached?.vector) {
      this.queryVectors.set(input.scope, { query: input.query, vector: queryEmbedding });
    }
    const adaptive = this.adaptiveE5 && queryEmbedding.length > 0;
    const matches = adaptive ? undefined : contextMatch(input.query, this.minSemanticSimilarity);
    const eligible = (fragment: MemoryFragment) =>
      isFragmentVisibleToScope(fragment, input.scope) &&
      isCurrentlyValid(fragment, this.clock()) &&
      (!include || include(fragment));
    const retrieveOpts = {
      // Compare candidates before the ranking cutoff: importance and BM25 can
      // otherwise displace the strongest raw cosine even when topK is one.
      topK: adaptive ? Math.max(topK, this.store.totalCount) : topK,
      queryEmbedding,
      taskType: input.taskType,
      ...(input.scope ? { scope: input.scope } : {}),
      accept: (fragment: MemoryFragment, cosine: number) =>
        eligible(fragment) && (!matches || matches(fragment, queryEmbedding.length ? cosine : 0)),
    };
    // External sources can ignore the pre-filter. Recheck before computing a margin.
    const candidates = this.candidateRetrieve
      ? (await this.candidateRetrieve(input.query, retrieveOpts)).filter((hit) =>
          retrieveOpts.accept(hit.fragment, hit.components.relevance),
        )
      : await this.retriever.retrieveAsync(input.query, retrieveOpts);
    if (!adaptive) return candidates.slice(0, topK);
    const admit = contextMatch(input.query, this.minSemanticSimilarity, candidates);
    const selected: RankedMemory[] = [];
    for (const hit of candidates) {
      if (admit(hit.fragment, hit.components.relevance)) selected.push(hit);
      if (selected.length >= topK) break;
    }
    return selected;
  }

  async build(input: BuildContextInput): Promise<ContextWindowSnapshot> {
    const ranked = await this.selectMemories(input);

    // 2) 着色
    const shaderOpts = input.traceId ? { traceId: input.traceId } : undefined;
    const shadeResult = await this.pipeline.process(ranked, input.taskType, shaderOpts);

    // 3) 拼最终 messages：systemPrompt 内嵌 memory，history + 当前 user query
    const memorySection = this.formatMemorySection(shadeResult.shaded);
    const finalSystem = memorySection
      ? `${input.systemPrompt.trim()}\n\n[记忆参考]\n${memorySection}`
      : input.systemPrompt;

    const messages: ChatMessage[] = [...input.history, { role: "user", content: input.query }];

    // 4) 计算 token 总量
    const memoryTokens = shadeResult.totalTokens;
    const inferredConvTokens =
      estimateTokens(input.systemPrompt) +
      messages.reduce(
        (s, m) => s + estimateTokens(typeof m.content === "string" ? m.content : ""),
        0,
      );
    // 只 patch memoryTokens；conversationTokens 按 F09 改为「当前完整消息集」
    // 的绝对量，不再逐轮累加同一历史（重复累加会虚报预算压力）。取与既有
    // 基线（宿主预置/上一轮完整集）的较大值，避免覆盖宿主给的占用基线。
    const prevSnapshot = this.pipeline.budgetTracker.snapshot;
    this.pipeline.patchBudget({
      memoryTokens,
      conversationTokens: Math.max(prevSnapshot.conversationTokens, inferredConvTokens),
    });

    const budget = this.pipeline.budgetTracker.snapshot;
    const totalTokens = memoryTokens + budget.conversationTokens;

    // 5) 自动压缩通知（不主动重新跑管线，由 caller 决定下一步；只发事件）
    if (this.hooks && this.pipeline.budgetTracker.needsCompaction(0.8)) {
      const hookOpts = input.traceId ? { traceId: input.traceId } : undefined;
      await this.hooks.emit(
        "event.CONTEXT_COMPACTED",
        {
          compactedMessages: shadeResult.outputCount,
          newBudgetUsage: this.pipeline.budgetTracker.usageRatio,
        },
        hookOpts,
      );
    }

    // F10：真正进入最终 prompt 的片段才记使用；同 usageEventId 幂等。
    if (input.usageEventId && !this.recordedUsageEvents.has(input.usageEventId)) {
      const injectedIds = shadeResult.shaded.map((s) => s.fragmentId);
      if (injectedIds.length > 0) {
        this.recordedUsageEvents.add(input.usageEventId);
        this.store.recordUsage(injectedIds);
        if (this.hooks) {
          await this.hooks.emit("event.MEMORY_INJECTED", {
            fragmentIds: injectedIds,
            usageEventId: input.usageEventId,
          });
        }
      }
    }

    return {
      systemPrompt: finalSystem,
      messages,
      memoryFragments: shadeResult.shaded,
      totalTokens,
      budget: {
        maxTokens: budget.maxTokens,
        used: totalTokens,
        available: this.pipeline.budgetTracker.availableTokens,
      },
    };
  }

  private formatMemorySection(shaded: ShadedFragment[]): string {
    if (shaded.length === 0) return "";
    return shaded
      .map(
        (s, i) =>
          `[#${i + 1} score=${s.score} lod=${s.lod} importance=${s.importance}]\n${s.content}`,
      )
      .join("\n\n");
  }

  /** 让 caller 通知系统提示 token 占用变更（影响 memoryBudget 计算）。 */
  patchBudget(patch: Partial<ContextBudget>): void {
    this.pipeline.patchBudget(patch);
  }

  /** 获取当前 budget 状态。 */
  get budget(): ContextBudget {
    return this.pipeline.budgetTracker.snapshot;
  }

  /** 上下文窗口占用：对话 + 记忆 + 系统提示，不含 reserved。 */
  usage(): { used: number; max: number; ratio: number } {
    const snap = this.budget;
    const used =
      snap.systemPromptTokens + snap.conversationTokens + snap.memoryTokens + snap.toolTokens;
    return {
      used,
      max: snap.maxTokens,
      ratio: this.pipeline.budgetTracker.usageRatio,
    };
  }
}

void (null as unknown as ContextWindowSnapshot);
