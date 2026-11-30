import {
  type EmbeddingProvider,
  type HookBus,
  type MemoryAssertion,
  type MemoryFragment,
  MemoryFragmentSchema,
  type MemoryKind,
  type MemoryType,
  SimpleEmbedder,
} from "@openintj/core";

export interface MemoryStoreConfig {
  maxShortTerm: number;
  maxWorking: number;
  /**
   * 兼容字段：当未注入 embedder 时使用 SimpleEmbedder(embeddingDim)。
   * 注入了 embedder 时此字段被 embedder.dimension 覆盖。
   */
  embeddingDim: number;
}

export const DEFAULT_MEMORY_STORE_CONFIG: MemoryStoreConfig = {
  maxShortTerm: 50,
  maxWorking: 20,
  embeddingDim: 64,
};

export interface AddOptions {
  importance?: number;
  taskTags?: readonly string[];
  metadata?: Record<string, unknown>;
  /** 用户自带 embedding；不传则用 store.embedder 生成。 */
  embedding?: readonly number[];
  summaries?: Record<number, string>;
  // ---- F08 生命周期 ----
  kind?: MemoryKind;
  assertion?: MemoryAssertion;
  validUntil?: number;
  canonicalKey?: string;
}

const lifecycleOf = (opts: AddOptions): Record<string, unknown> => ({
  ...(opts.kind ? { kind: opts.kind } : {}),
  ...(opts.assertion ? { assertion: opts.assertion } : {}),
  ...(opts.validUntil !== undefined ? { validUntil: opts.validUntil } : {}),
  ...(opts.canonicalKey ? { canonicalKey: opts.canonicalKey } : {}),
});

const blankFragment = (
  content: string,
  opts: AddOptions,
  importance: number,
  memoryType: MemoryType,
): MemoryFragment =>
  MemoryFragmentSchema.parse({
    content,
    embedding: opts.embedding ? [...opts.embedding] : [],
    importance: opts.importance ?? importance,
    taskTags: opts.taskTags ? [...opts.taskTags] : [],
    metadata: opts.metadata ?? {},
    summaries: opts.summaries ?? {},
    memoryType,
    ...lifecycleOf(opts),
  });

export interface MemoryStoreOpts {
  /** 嵌入提供方；不提供则用 SimpleEmbedder(config.embeddingDim)。 */
  embedder?: EmbeddingProvider;
  /**
   * 可选 HookBus：注入后每次写入/晋升/移除会 emit `event.MEMORY_WRITTEN`（fire-and-forget）。
   * 不注入则零开销。用于把记忆写入广播给增量检索索引等消费方。
   */
  hooks?: HookBus;
}

/**
 * 记忆存储 v1：三层（短期 / 工作 / 长期），溢出时自动迁移。
 * - 短期溢出 → 长期（不丢）
 * - 工作记忆溢出 → 直接丢弃最旧（属于会话级临时数据）
 *
 * 嵌入策略：
 * - 同步 embedder：addShortTerm/addWorking/addLongTerm 直接同步返回 fragment
 * - 异步 embedder：使用 addShortTermAsync/...Async 系列，否则需提前提供 opts.embedding
 *
 * 默认 embedder = SimpleEmbedder（同步），保证 CI 与现有 API 兼容。
 */
export class MemoryStore {
  readonly config: MemoryStoreConfig;
  readonly embedder: EmbeddingProvider;
  readonly shortTerm: MemoryFragment[] = [];
  readonly working: MemoryFragment[] = [];
  readonly longTerm: MemoryFragment[] = [];
  protected readonly hooks: HookBus | undefined;

  constructor(cfg: Partial<MemoryStoreConfig> = {}, opts: MemoryStoreOpts = {}) {
    this.config = { ...DEFAULT_MEMORY_STORE_CONFIG, ...cfg };
    this.embedder = opts.embedder ?? new SimpleEmbedder(this.config.embeddingDim);
    this.hooks = opts.hooks;
    // dim 对齐
    (this.config as { embeddingDim: number }).embeddingDim = this.embedder.dimension;
  }

  /**
   * 发出记忆写入事件。add* 系列是同步 API，故 fire-and-forget（不 await emit），
   * 错误吞掉避免污染主流程（HookBus 非 strict 模式本身也会吞 handler 抛错）。
   */
  protected emitWrite(fragment: MemoryFragment, op: "add" | "update" | "remove"): void {
    if (!this.hooks) return;
    void this.hooks.emit("event.MEMORY_WRITTEN", { fragment, op }).catch(() => {});
  }

  // ---------- 同步 API（要求 embedder 同步或 opts.embedding 提供） ----------

  addShortTerm(content: string, opts: AddOptions = {}): MemoryFragment {
    if (!content.trim() && opts.embedding === undefined) {
      return blankFragment(content, opts, 0.5, "short_term");
    }
    const fragment = this.makeFragmentSync(content, opts, 0.5, "short_term");
    this.pushShortTerm(fragment);
    this.emitWrite(fragment, "add");
    return fragment;
  }

  addWorking(content: string, opts: AddOptions = {}): MemoryFragment {
    const fragment = this.makeFragmentSync(content, opts, 0.7, "working");
    this.pushWorking(fragment);
    this.emitWrite(fragment, "add");
    return fragment;
  }

  addLongTerm(content: string, opts: AddOptions = {}): MemoryFragment {
    const fragment = this.makeFragmentSync(content, opts, 0.5, "long_term");
    this.longTerm.push(fragment);
    this.emitWrite(fragment, "add");
    return fragment;
  }

  // ---------- 异步 API（任何 embedder 都可用） ----------

  async addShortTermAsync(content: string, opts: AddOptions = {}): Promise<MemoryFragment> {
    if (!content.trim() && opts.embedding === undefined) {
      return blankFragment(content, opts, 0.5, "short_term");
    }
    const fragment = await this.makeFragmentAsync(content, opts, 0.5, "short_term");
    this.pushShortTerm(fragment);
    this.emitWrite(fragment, "add");
    return fragment;
  }

  async addWorkingAsync(content: string, opts: AddOptions = {}): Promise<MemoryFragment> {
    const fragment = await this.makeFragmentAsync(content, opts, 0.7, "working");
    this.pushWorking(fragment);
    this.emitWrite(fragment, "add");
    return fragment;
  }

  async addLongTermAsync(content: string, opts: AddOptions = {}): Promise<MemoryFragment> {
    const fragment = await this.makeFragmentAsync(content, opts, 0.5, "long_term");
    this.longTerm.push(fragment);
    this.emitWrite(fragment, "add");
    return fragment;
  }

  clearWorking(): void {
    this.working.length = 0;
  }

  /**
   * F10：实际注入 prompt 后才记使用（retrieval 不算使用）。
   * 返回实际命中的条数；幂等由调用方以 usageEventId 保证。
   */
  recordUsage(fragmentIds: readonly string[], nowSec: number = Date.now() / 1000): number {
    const wanted = new Set(fragmentIds);
    let recorded = 0;
    for (const list of [this.shortTerm, this.working, this.longTerm]) {
      for (const f of list) {
        if (wanted.has(f.fragmentId)) {
          f.accessCount += 1;
          f.lastAccessed = nowSec;
          recorded++;
        }
      }
    }
    return recorded;
  }

  /** F08：按 canonicalKey 查找当前主张（纠正/取代用）。 */
  findByCanonicalKey(canonicalKey: string): MemoryFragment[] {
    return this.all.filter((f) => f.canonicalKey === canonicalKey && !f.supersededBy);
  }

  remove(fragmentId: string): boolean {
    for (const list of [this.shortTerm, this.working, this.longTerm]) {
      const idx = list.findIndex((f) => f.fragmentId === fragmentId);
      if (idx >= 0) {
        const [removed] = list.splice(idx, 1);
        if (removed) this.emitWrite(removed, "remove");
        return true;
      }
    }
    return false;
  }

  get all(): readonly MemoryFragment[] {
    return [...this.shortTerm, ...this.working, ...this.longTerm];
  }

  get totalCount(): number {
    return this.shortTerm.length + this.working.length + this.longTerm.length;
  }

  countsByTier(): Record<MemoryType, number> {
    return {
      short_term: this.shortTerm.length,
      working: this.working.length,
      long_term: this.longTerm.length,
    };
  }

  // ---------- private ----------

  private pushShortTerm(fragment: MemoryFragment): void {
    this.shortTerm.push(fragment);
    while (this.shortTerm.length > this.config.maxShortTerm) {
      const oldest = this.shortTerm.shift();
      if (oldest) {
        oldest.memoryType = "long_term";
        this.longTerm.push(oldest);
        // 晋升只改了 memoryType，内容/embedding 不变 → 下发 update 让消费方刷新元数据。
        this.emitWrite(oldest, "update");
      }
    }
  }

  private pushWorking(fragment: MemoryFragment): void {
    this.working.push(fragment);
    while (this.working.length > this.config.maxWorking) {
      const discarded = this.working.shift();
      if (discarded) this.emitWrite(discarded, "remove");
    }
  }

  private makeFragmentSync(
    content: string,
    opts: AddOptions,
    defaultImportance: number,
    memoryType: MemoryType,
  ): MemoryFragment {
    let embedding: number[];
    if (opts.embedding !== undefined) {
      embedding = [...opts.embedding];
    } else {
      const r = this.embedder.embed(content);
      if (r instanceof Promise) {
        throw new Error(
          `MemoryStore: embedder '${this.embedder.name}' is async; use addShortTermAsync/... instead`,
        );
      }
      embedding = r;
    }
    return MemoryFragmentSchema.parse({
      content,
      embedding,
      importance: opts.importance ?? defaultImportance,
      taskTags: opts.taskTags ? [...opts.taskTags] : [],
      metadata: opts.metadata ?? {},
      summaries: opts.summaries ?? {},
      memoryType,
      ...lifecycleOf(opts),
    });
  }

  private async makeFragmentAsync(
    content: string,
    opts: AddOptions,
    defaultImportance: number,
    memoryType: MemoryType,
  ): Promise<MemoryFragment> {
    const embedding =
      opts.embedding !== undefined
        ? [...opts.embedding]
        : await Promise.resolve(this.embedder.embed(content));
    return MemoryFragmentSchema.parse({
      content,
      embedding,
      importance: opts.importance ?? defaultImportance,
      taskTags: opts.taskTags ? [...opts.taskTags] : [],
      metadata: opts.metadata ?? {},
      summaries: opts.summaries ?? {},
      memoryType,
      ...lifecycleOf(opts),
    });
  }

  /**
   * F08 纠正：以 replacement 取代 oldFragmentId——旧值标记 supersededBy
   * 并移出三层（所有召回入口即刻不可见），新值保持 replacement 自身的 tier。
   * 返回被取代的旧 fragment（不存在时 undefined）。
   */
  supersedeFragment(
    oldFragmentId: string,
    replacement: MemoryFragment,
  ): MemoryFragment | undefined {
    for (const list of [this.shortTerm, this.working, this.longTerm]) {
      const idx = list.findIndex((f) => f.fragmentId === oldFragmentId);
      if (idx >= 0) {
        const [old] = list.splice(idx, 1);
        if (!old) return undefined;
        old.supersededBy = replacement.fragmentId;
        this.emitWrite(old, "remove");
        return old;
      }
    }
    return undefined;
  }
}
