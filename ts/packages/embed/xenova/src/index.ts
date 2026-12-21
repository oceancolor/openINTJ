import type { EmbeddingProvider } from "@openintj/core";
import { z } from "zod";

const DEFAULT_MODEL = "Xenova/all-MiniLM-L6-v2";

export const XenovaEmbedderConfigSchema = z.object({
  /**
   * 模型 ID（HuggingFace 格式）。默认 Xenova/all-MiniLM-L6-v2 (384 维)。
   * 可选：Xenova/bge-small-en-v1.5 (384), Xenova/multilingual-e5-small (384)
   */
  model: z.string().default(DEFAULT_MODEL),
  /** 平均池化（推荐 mean）或取 CLS。 */
  pooling: z.enum(["mean", "cls"]).default("mean"),
  /** 是否对输出做 L2 归一化（推荐 true，方便 cosineSimilarity）。 */
  normalize: z.boolean().default(true),
  /** 模型缓存目录（默认 transformers 自定义路径）。 */
  cacheDir: z.string().optional(),
});
export type XenovaEmbedderConfig = z.infer<typeof XenovaEmbedderConfigSchema>;

type FeatureExtractionPipeline = (
  text: string | string[],
  opts?: { pooling?: "mean" | "cls"; normalize?: boolean },
) => Promise<{ data: Float32Array | number[]; dims: number[] }>;

interface XenovaModule {
  pipeline: (
    task: string,
    model: string,
    options?: { cache_dir: string },
  ) => Promise<FeatureExtractionPipeline>;
}

/**
 * XenovaEmbedder —— 使用 @xenova/transformers 在本地（CPU/WebGPU）做嵌入。
 *
 * 注意：
 * - 首次使用会下载模型权重（~80MB-300MB），缓存在 ~/.cache/huggingface 或 cacheDir。
 * - @xenova/transformers 是 peerDependency，需要用户显式安装：
 *   `pnpm add @xenova/transformers`
 *
 * 使用：
 * ```ts
 * const embedder = new XenovaEmbedder();
 * await embedder.warmup();      // 可选预热
 * const v = await embedder.embed("hello");
 * ```
 */
export class XenovaEmbedder implements EmbeddingProvider {
  readonly name: string;
  readonly config: XenovaEmbedderConfig;
  readonly fingerprintModel: string;
  private readonly usesE5Prefixes: boolean;
  private _dimension = 0;
  private pipelinePromise?: Promise<FeatureExtractionPipeline>;

  constructor(config: Partial<XenovaEmbedderConfig> = {}) {
    this.config = XenovaEmbedderConfigSchema.parse(config);
    const { model, pooling, normalize } = this.config;
    this.name = `xenova:${model}`;
    // Instruction-tuned E5 checkpoints use a caller-supplied task instruction.
    this.usesE5Prefixes = /^multilingual-e5-(?:small|base|large)$/i.test(
      model.split(/[\\/]/).at(-1) ?? "",
    );
    // The original runtime stored "xenova" as the model for default MiniLM.
    // Cache location does not change embeddings, but pooling and normalization do.
    this.fingerprintModel =
      model === DEFAULT_MODEL && pooling === "mean" && normalize
        ? "xenova"
        : `${model}|pooling=${pooling}|normalize=${normalize}|prefix=${this.usesE5Prefixes ? "e5-v1" : "none"}`;
  }

  get dimension(): number {
    return this._dimension;
  }

  private async getPipeline(): Promise<FeatureExtractionPipeline> {
    if (!this.pipelinePromise) {
      this.pipelinePromise = (async () => {
        const mod = (await import("@xenova/transformers").catch((e) => {
          throw new Error(
            `XenovaEmbedder: failed to load @xenova/transformers (install it as peer dep). Cause: ${
              (e as Error).message
            }`,
          );
        })) as XenovaModule;
        return mod.pipeline(
          "feature-extraction",
          this.config.model,
          this.config.cacheDir ? { cache_dir: this.config.cacheDir } : undefined,
        );
      })();
    }
    return this.pipelinePromise;
  }

  async warmup(): Promise<void> {
    await this.getPipeline();
  }

  embed(text: string): Promise<number[]> {
    return this.embedText(this.usesE5Prefixes ? `passage: ${text}` : text);
  }

  /** Search query encoding. Symmetric matching can use embed on both sides. */
  embedQuery(text: string): Promise<number[]> {
    return this.embedText(this.usesE5Prefixes ? `query: ${text}` : text);
  }

  private async embedText(text: string): Promise<number[]> {
    const pipe = await this.getPipeline();
    const result = await pipe(text, {
      pooling: this.config.pooling,
      normalize: this.config.normalize,
    });
    const arr = Array.from(result.data);
    if (this._dimension === 0) this._dimension = arr.length;
    return arr;
  }

  async embedBatch(texts: readonly string[]): Promise<number[][]> {
    const out: number[][] = [];
    for (const text of texts) {
      out.push(await this.embed(text));
    }
    return out;
  }
}

export const loadXenovaEmbedderConfigFromEnv = (
  env: Record<string, string | undefined> = process.env,
): XenovaEmbedderConfig => {
  const cfg: Partial<XenovaEmbedderConfig> = {};
  const model = env.XENOVA_MODEL?.trim();
  if (model) cfg.model = model;
  if (env.XENOVA_POOLING === "mean" || env.XENOVA_POOLING === "cls") {
    cfg.pooling = env.XENOVA_POOLING;
  }
  if (env.XENOVA_NORMALIZE !== undefined) {
    cfg.normalize = env.XENOVA_NORMALIZE !== "false";
  }
  if (env.XENOVA_CACHE_DIR) cfg.cacheDir = env.XENOVA_CACHE_DIR;
  return XenovaEmbedderConfigSchema.parse(cfg);
};
