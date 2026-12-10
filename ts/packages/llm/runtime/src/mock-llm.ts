import type {
  ChatMessage,
  ChatOptions,
  LlmClient,
  LlmStatus,
  MediaGenerationOptions,
  MediaGenerationResult,
} from "@openintj/core";

/** 显式 mock LLM：不依赖 Hunyuan，状态 mode=mock 可识别。 */
export class MockLlmClient implements LlmClient {
  readonly name = "mock-llm";

  async chat(messages: ChatMessage[], _opts?: ChatOptions): Promise<string> {
    const last = [...messages].reverse().find((m) => m.role === "user");
    const q =
      typeof last?.content === "string"
        ? last.content
        : Array.isArray(last?.content)
          ? last.content.map((p) => (p.type === "text" ? p.text : "")).join("")
          : "";
    return `[mock] 收到：${q.slice(0, 200)}`;
  }

  async visionChat(
    messages: ChatMessage[],
    _image: { base64: string; mimeType: string },
    opts?: ChatOptions,
  ): Promise<string> {
    return this.chat(messages, opts);
  }

  getStatus(): LlmStatus {
    return {
      provider: "mock",
      model: "mock-template",
      available: true,
      mode: "mock",
      status: "connected",
      visionSupported: false,
    };
  }

  /** P2-6: mock returns a tiny placeholder so contract tests need no live API. */
  async generateVideo(
    prompt: string,
    opts?: MediaGenerationOptions,
  ): Promise<MediaGenerationResult> {
    const jobId = "mock-video-job";
    await playMockMediaProgress("video", jobId, opts);
    const body = new TextEncoder().encode(`[mock-video] ${prompt.slice(0, 80)}`);
    return { mimeType: "video/mp4", bytes: body, jobId };
  }

  async generate3D(prompt: string, opts?: MediaGenerationOptions): Promise<MediaGenerationResult> {
    const jobId = "mock-3d-job";
    await playMockMediaProgress("mesh", jobId, opts);
    const body = new TextEncoder().encode(`[mock-3d] ${prompt.slice(0, 80)}`);
    return { mimeType: "model/gltf-binary", bytes: body, jobId };
  }
}

/** Desktop 进度 UX：mock 也走 submitted → polling → done，不假装真视频。 */
const playMockMediaProgress = async (
  kind: "video" | "mesh",
  jobId: string,
  opts?: MediaGenerationOptions,
): Promise<void> => {
  const steps: Array<{
    stage: "submitted" | "polling" | "done";
    status: string;
    elapsedMs: number;
    holdMs: number;
  }> = [
    { stage: "submitted", status: "queued", elapsedMs: 0, holdMs: 400 },
    { stage: "polling", status: "running", elapsedMs: 400, holdMs: 1200 },
    { stage: "done", status: "succeeded", elapsedMs: 1600, holdMs: 0 },
  ];
  for (const step of steps) {
    opts?.onProgress?.({
      kind,
      stage: step.stage,
      status: step.status,
      jobId,
      elapsedMs: step.elapsedMs,
    });
    if (step.holdMs > 0) await pause(step.holdMs, opts?.signal);
  }
};

const pause = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason instanceof Error ? signal.reason : new Error("aborted"));
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(signal.reason instanceof Error ? signal.reason : new Error("aborted"));
      },
      { once: true },
    );
  });
