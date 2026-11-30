import {
  AgentError,
  type ChatMessage,
  type ChatOptions,
  ErrorCode,
  type LlmClient,
  type LlmStatus,
  type MediaGenerationOptions,
  type MediaGenerationResult,
} from "@openintj/core";

/**
 * 包装真实 LLM adapter：禁止内部静默 mock。
 * 网络/HTTP 失败直接抛错（显式选择 ollama/hunyuan 时使用）。
 * Media methods are forwarded only when the inner client implements them (P3-6).
 */
export class StrictLlmWrapper implements LlmClient {
  generateImage?: (prompt: string, opts?: MediaGenerationOptions) => Promise<MediaGenerationResult>;
  generateVideo?: (prompt: string, opts?: MediaGenerationOptions) => Promise<MediaGenerationResult>;
  generate3D?: (prompt: string, opts?: MediaGenerationOptions) => Promise<MediaGenerationResult>;

  constructor(
    private readonly inner: LlmClient,
    private readonly label: string,
  ) {
    if (typeof inner.generateImage === "function") {
      this.generateImage = (prompt, opts) => inner.generateImage!(prompt, opts);
    }
    if (typeof inner.generateVideo === "function") {
      this.generateVideo = (prompt, opts) => inner.generateVideo!(prompt, opts);
    }
    if (typeof inner.generate3D === "function") {
      this.generate3D = (prompt, opts) => inner.generate3D!(prompt, opts);
    }
  }

  /** Expose wrapped client for duck-typed media helpers (image) and diagnostics. */
  get wrapped(): LlmClient {
    return this.inner;
  }

  async chat(messages: ChatMessage[], opts?: ChatOptions): Promise<string> {
    try {
      const out = await this.inner.chat(messages, opts);
      const st = this.inner.getStatus();
      if (st.mode === "mock" || st.status === "degraded") {
        throw new AgentError({
          code: ErrorCode.INTERNAL_ERROR,
          message: `${this.label} 不可用（status=${st.status}, mode=${st.mode}）${st.lastError ? `: ${st.lastError}` : ""}`,
          retriable: true,
        });
      }
      return out;
    } catch (e) {
      if (opts?.signal?.aborted) {
        const reason = opts.signal.reason;
        if (reason instanceof Error) throw reason;
      }
      if (e instanceof AgentError) throw e;
      throw new AgentError({
        code: ErrorCode.INTERNAL_ERROR,
        message: `${this.label} 调用失败: ${e instanceof Error ? e.message : String(e)}`,
        retriable: true,
        cause: e instanceof Error ? e : undefined,
      });
    }
  }

  async visionChat(
    messages: ChatMessage[],
    image: { base64: string; mimeType: string },
    opts?: ChatOptions,
  ): Promise<string> {
    try {
      const out = await this.inner.visionChat(messages, image, opts);
      const st = this.inner.getStatus();
      if (st.mode === "mock" || st.status === "degraded") {
        throw new AgentError({
          code: ErrorCode.INTERNAL_ERROR,
          message: `${this.label} 不可用（status=${st.status}, mode=${st.mode}）${st.lastError ? `: ${st.lastError}` : ""}`,
          retriable: true,
        });
      }
      return out;
    } catch (e) {
      if (opts?.signal?.aborted) {
        const reason = opts.signal.reason;
        if (reason instanceof Error) throw reason;
      }
      if (e instanceof AgentError) throw e;
      throw new AgentError({
        code: ErrorCode.INTERNAL_ERROR,
        message: `${this.label} 视觉调用失败: ${e instanceof Error ? e.message : String(e)}`,
        retriable: true,
        cause: e instanceof Error ? e : undefined,
      });
    }
  }

  getStatus(): LlmStatus {
    return this.inner.getStatus();
  }
}
