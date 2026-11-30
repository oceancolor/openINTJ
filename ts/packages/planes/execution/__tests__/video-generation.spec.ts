import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AgentError, ErrorCode, type LlmClient } from "@openintj/core";
import { afterEach, describe, expect, it } from "vitest";
import {
  fulfill3DGeneration,
  fulfill3DGenerationTask,
  fulfillVideoGeneration,
  fulfillVideoGenerationTask,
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

describe("P3-6 media task skip gate", () => {
  const dirs: string[] = [];
  afterEach(() => {
    for (const d of dirs.splice(0)) {
      try {
        rmSync(d, { recursive: true, force: true });
      } catch {
        /* ignore */
      }
    }
  });

  it("skips when provider lacks generateVideo", async () => {
    const dir = mkdtempSync(join(tmpdir(), "oi-media-"));
    dirs.push(dir);
    const llm: LlmClient = {
      chat: async () => "",
      visionChat: async () => "",
      getStatus: () => ({
        provider: "x",
        model: "x",
        available: true,
        mode: "live",
        status: "connected",
        visionSupported: false,
      }),
    };
    const out = await fulfillVideoGenerationTask({
      query: "生成一段产品视频",
      workspaceRoot: dir,
      taskId: "t1",
      llm,
    });
    expect(out.status).toBe("skipped");
    if (out.status === "skipped") expect(out.reason).toBe("unsupported");
  });

  it("skips on quota errors without writing fake media", async () => {
    const dir = mkdtempSync(join(tmpdir(), "oi-media-"));
    dirs.push(dir);
    const llm: LlmClient = {
      chat: async () => "",
      visionChat: async () => "",
      getStatus: () => ({
        provider: "x",
        model: "x",
        available: true,
        mode: "live",
        status: "connected",
        visionSupported: false,
      }),
      generate3D: async () => {
        throw new AgentError({
          code: ErrorCode.CONFIG_MISSING,
          message: "Hunyuan 生3D失败 (402): 未开通",
          retriable: false,
          details: { status: 402 },
        });
      },
    };
    const out = await fulfill3DGenerationTask({
      query: "生成一个三维模型",
      workspaceRoot: dir,
      taskId: "t1",
      llm,
    });
    expect(out.status).toBe("skipped");
    if (out.status === "skipped") expect(out.reason).toBe("quota");
  });

  it("writes bytes on completed video", async () => {
    const dir = mkdtempSync(join(tmpdir(), "oi-media-"));
    dirs.push(dir);
    const llm: LlmClient = {
      chat: async () => "",
      visionChat: async () => "",
      getStatus: () => ({
        provider: "x",
        model: "x",
        available: true,
        mode: "live",
        status: "connected",
        visionSupported: false,
      }),
      generateVideo: async () => ({
        mimeType: "video/mp4",
        bytes: new TextEncoder().encode("fake-mp4"),
        jobId: "j",
      }),
    };
    const out = await fulfillVideoGenerationTask({
      query: "生成视频",
      workspaceRoot: dir,
      taskId: "t9",
      llm,
    });
    expect(out.status).toBe("completed");
    if (out.status === "completed") expect(out.path).toContain("video.mp4");
  });
});
