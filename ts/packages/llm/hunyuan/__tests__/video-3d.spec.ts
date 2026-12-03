import { AgentError, ErrorCode } from "@openintj/core";
import { afterEach, describe, expect, it, vi } from "vitest";
import { HunyuanClient } from "../src/client.js";
import { generateHunyuan3D } from "../src/three-d.js";
import { generateHunyuanVideo } from "../src/video.js";

describe("P3-6 Hunyuan video / 3D", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("generateHunyuanVideo submits then polls until succeeded", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/generation") && init?.method === "POST") {
        return {
          ok: true,
          text: async () => JSON.stringify({ task_id: "t-video-1", created: 1, request_id: "r1" }),
        };
      }
      if (url.includes("/tasks/t-video-1")) {
        return {
          ok: true,
          text: async () =>
            JSON.stringify({
              task_id: "t-video-1",
              status: "succeeded",
              videos: [{ url: "https://cdn.example/out.mp4" }],
            }),
        };
      }
      if (url.includes("cdn.example/out.mp4")) {
        return {
          ok: true,
          arrayBuffer: async () => new TextEncoder().encode("mp4-bytes").buffer,
        };
      }
      return { ok: false, status: 404, text: async () => "no" };
    }) as unknown as typeof fetch;

    const stages: string[] = [];
    const result = await generateHunyuanVideo({
      apiKey: "k",
      baseUrl: "https://tokenhub.tencentmaas.com/v1",
      prompt: "一只小狗在草地上奔跑",
      pollIntervalMs: 1,
      timeoutMs: 5_000,
      fetchImpl,
      onProgress: (event) => {
        stages.push(event.stage);
      },
    });
    expect(result.jobId).toBe("t-video-1");
    expect(result.url).toContain("out.mp4");
    expect(result.mimeType).toBe("video/mp4");
    expect(result.bytes?.byteLength).toBeGreaterThan(0);
    expect(stages).toContain("submitted");
    expect(stages).toContain("done");
  });

  it("generateHunyuanVideo fails closed on 402 quota", async () => {
    const fetchImpl = vi.fn(async () => ({
      ok: false,
      status: 402,
      text: async () => JSON.stringify({ status: "failed", error: { message: "no quota" } }),
    })) as unknown as typeof fetch;

    await expect(
      generateHunyuanVideo({
        apiKey: "k",
        baseUrl: "https://tokenhub.tencentmaas.com/v1",
        prompt: "demo",
        fetchImpl,
      }),
    ).rejects.toMatchObject({
      code: ErrorCode.CONFIG_MISSING,
    });
  });

  it("generateHunyuan3D submits then polls until completed", async () => {
    let polls = 0;
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/api/3d/submit")) {
        return {
          ok: true,
          text: async () =>
            JSON.stringify({ id: "3d-1", status: "queued", object: "3d_job", created_at: 1 }),
        };
      }
      if (url.includes("/api/3d/query")) {
        polls += 1;
        if (polls < 2) {
          return {
            ok: true,
            text: async () => JSON.stringify({ id: "3d-1", status: "in_progress" }),
          };
        }
        return {
          ok: true,
          text: async () =>
            JSON.stringify({
              id: "3d-1",
              status: "completed",
              data: [{ glb: "https://cdn.example/model.glb" }],
            }),
        };
      }
      if (url.includes("model.glb")) {
        return {
          ok: true,
          arrayBuffer: async () => new TextEncoder().encode("glb").buffer,
        };
      }
      return { ok: false, status: 404, text: async () => "no" };
    }) as unknown as typeof fetch;

    const result = await generateHunyuan3D({
      apiKey: "k",
      baseUrl: "https://tokenhub.tencentmaas.com/v1",
      prompt: "一只小猫",
      pollIntervalMs: 1,
      timeoutMs: 5_000,
      fetchImpl,
    });
    expect(result.jobId).toBe("3d-1");
    expect(result.url).toContain("model.glb");
    expect(result.mimeType).toBe("model/gltf-binary");
  });

  it("HunyuanClient.generateVideo / generate3D are wired", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("hunyuan-video/generation")) {
        return {
          ok: true,
          text: async () => JSON.stringify({ task_id: "v1", created: 1 }),
        };
      }
      if (url.includes("/tasks/v1")) {
        return {
          ok: true,
          text: async () =>
            JSON.stringify({
              status: "succeeded",
              videos: [{ url: "https://cdn.example/a.mp4" }],
            }),
        };
      }
      if (url.includes("/api/3d/submit")) {
        return {
          ok: true,
          text: async () => JSON.stringify({ id: "d1", status: "queued" }),
        };
      }
      if (url.includes("/api/3d/query")) {
        return {
          ok: true,
          text: async () =>
            JSON.stringify({
              status: "completed",
              data: [{ glb: "https://cdn.example/b.glb" }],
            }),
        };
      }
      if (url.includes("cdn.example")) {
        return { ok: true, arrayBuffer: async () => new ArrayBuffer(4) };
      }
      return { ok: false, status: 404, text: async () => "" };
    });
    vi.stubGlobal("fetch", fetchImpl);

    const c = new HunyuanClient({ apiKey: "k" });
    const video = await c.generateVideo("跑", { pollIntervalMs: 1, timeoutMs: 5_000 });
    expect(video.jobId).toBe("v1");
    const mesh = await c.generate3D("猫", { pollIntervalMs: 1, timeoutMs: 5_000 });
    expect(mesh.jobId).toBe("d1");
  });

  it("missing api key is AgentError CONFIG_MISSING", async () => {
    await expect(
      generateHunyuanVideo({
        apiKey: "",
        baseUrl: "https://tokenhub.tencentmaas.com/v1",
        prompt: "x",
      }),
    ).rejects.toBeInstanceOf(AgentError);
  });
});
