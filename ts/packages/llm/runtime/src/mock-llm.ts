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
    _opts?: MediaGenerationOptions,
  ): Promise<MediaGenerationResult> {
    const body = new TextEncoder().encode(`[mock-video] ${prompt.slice(0, 80)}`);
    return { mimeType: "video/mp4", bytes: body, jobId: "mock-video-job" };
  }

  async generate3D(
    prompt: string,
    _opts?: MediaGenerationOptions,
  ): Promise<MediaGenerationResult> {
    const body = new TextEncoder().encode(`[mock-3d] ${prompt.slice(0, 80)}`);
    return { mimeType: "model/gltf-binary", bytes: body, jobId: "mock-3d-job" };
  }
}
