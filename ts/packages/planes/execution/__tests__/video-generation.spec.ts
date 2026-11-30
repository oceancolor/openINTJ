import type { LlmClient } from "@openintj/core";
import { describe, expect, it } from "vitest";
import {
  fulfill3DGeneration,
  fulfillVideoGeneration,
  pollUntilMediaReady,
  requests3DGeneration,
  requestsVideoGeneration,
} from "../src/video-generation.js";

const stubLlm = (): LlmClient => ({
  chat: async () => "",
  visionChat: async () => "",
  getStatus: () => ({
    provider: "mock",
    model: "mock",
    available: true,
    mode: "mock",
    status: "connected",
    visionSupported: false,
  }),
  generateVideo: async (prompt) => ({
    mimeType: "video/mp4",
    bytes: new TextEncoder().encode(prompt),
    jobId: "v1",
  }),
  generate3D: async (prompt) => ({
    mimeType: "model/gltf-binary",
    bytes: new TextEncoder().encode(prompt),
    jobId: "d1",
  }),
});

describe("P2-6 video/3D generation contract", () => {
  it("detects intents conservatively", () => {
    expect(requestsVideoGeneration("生成一段产品介绍视频")).toBe(true);
    expect(requestsVideoGeneration("写一篇文章")).toBe(false);
    expect(requests3DGeneration("生成一个三维模型")).toBe(true);
  });

  it("calls explicit LlmClient methods (no duck typing)", async () => {
    const llm = stubLlm();
    const video = await fulfillVideoGeneration({ prompt: "demo", llm });
    expect(video.mimeType).toBe("video/mp4");
    expect(video.bytes?.byteLength).toBeGreaterThan(0);

    const mesh = await fulfill3DGeneration({ prompt: "cube", llm });
    expect(mesh.mimeType).toContain("model");
  });

  it("pollUntilMediaReady resolves after pending ticks", async () => {
    let n = 0;
    const result = await pollUntilMediaReady(
      async () => {
        n += 1;
        if (n < 3) return { pending: true as const };
        return { mimeType: "video/mp4", jobId: "j1" };
      },
      { pollIntervalMs: 1, timeoutMs: 1000 },
    );
    expect(result.jobId).toBe("j1");
    expect(n).toBe(3);
  });
});
