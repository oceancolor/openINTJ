import { mkdir, writeFile } from "node:fs/promises";
import { dirname, extname } from "node:path";
import {
  AgentError,
  ErrorCode,
  type LlmClient,
  type MediaGenerationOptions,
  type MediaGenerationResult,
  type MediaProgressEvent,
} from "@openintj/core";
import { resolveInRoot } from "./workspace-tools.js";

/** P2-6 生视频意图（保守：需明确视频关键词）。 */
export const requestsVideoGeneration = (query: string): boolean =>
  /(?:生成|制作|create|generate).{0,40}(?:视频|短片|video|clip)/iu.test(query) ||
  /(?:文生视频|text[- ]to[- ]video)/iu.test(query);

/** P2-6 3D 意图。 */
export const requests3DGeneration = (query: string): boolean =>
  /(?:生成|制作|create|generate).{0,40}(?:3d|三维|模型|mesh)/iu.test(query) ||
  /(?:文生3d|text[- ]to[- ]3d)/iu.test(query);

/**
 * Poll helper for async media jobs. `tick` should return a result when ready,
 * or `{ pending: true }` while the provider job is still running.
 */
export const pollUntilMediaReady = async (
  tick: () => Promise<MediaGenerationResult | { pending: true }>,
  opts: { pollIntervalMs?: number; timeoutMs?: number; signal?: AbortSignal } = {},
): Promise<MediaGenerationResult> => {
  const interval = opts.pollIntervalMs ?? 1_000;
  const timeout = opts.timeoutMs ?? 120_000;
  const started = Date.now();
  for (;;) {
    if (opts.signal?.aborted) {
      throw new Error("media generation aborted");
    }
    const next = await tick();
    if (!("pending" in next)) return next;
    if (Date.now() - started >= timeout) {
      throw new Error(`media generation timed out after ${timeout}ms`);
    }
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(resolve, interval);
      opts.signal?.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          reject(new Error("media generation aborted"));
        },
        { once: true },
      );
    });
  }
};

/** Call explicit LlmClient.generateVideo — no duck typing. */
export const fulfillVideoGeneration = async (opts: {
  prompt: string;
  llm: LlmClient;
  signal?: AbortSignal;
}): Promise<MediaGenerationResult> => {
  if (typeof opts.llm.generateVideo !== "function") {
    throw new Error("LLM provider does not implement generateVideo");
  }
  return opts.llm.generateVideo(opts.prompt, opts.signal ? { signal: opts.signal } : undefined);
};

/** Call explicit LlmClient.generate3D — no duck typing. */
export const fulfill3DGeneration = async (opts: {
  prompt: string;
  llm: LlmClient;
  signal?: AbortSignal;
}): Promise<MediaGenerationResult> => {
  if (typeof opts.llm.generate3D !== "function") {
    throw new Error("LLM provider does not implement generate3D");
  }
  return opts.llm.generate3D(opts.prompt, opts.signal ? { signal: opts.signal } : undefined);
};

export type MediaTaskOutcome =
  | {
      status: "completed";
      path: string;
      finalAnswer: string;
      jobId?: string;
    }
  | {
      status: "skipped";
      finalAnswer: string;
      reason: "unsupported" | "quota" | "error";
      detail: string;
    };

const isQuotaError = (error: unknown): boolean => {
  if (error instanceof AgentError) {
    const status = (error.details as { status?: number } | undefined)?.status;
    if (status === 402 || status === 403) return true;
    if (
      error.code === ErrorCode.CONFIG_MISSING &&
      /额度|后付费|402|403|开通/u.test(error.message)
    ) {
      return true;
    }
  }
  const msg = error instanceof Error ? error.message : String(error);
  return /402|403|额度|后付费|未开通/u.test(msg);
};

const extensionForVideo = (mimeType: string, url?: string): string => {
  if (url && extname(url.split("?")[0] ?? "").length > 1) {
    return extname(url.split("?")[0] ?? "").slice(1);
  }
  if (mimeType.includes("webm")) return "webm";
  return "mp4";
};

const extensionFor3D = (mimeType: string, url?: string): string => {
  if (url) {
    const pathOnly = url.split("?")[0] ?? "";
    const ext = extname(pathOnly).slice(1).toLowerCase();
    if (ext) return ext;
  }
  if (mimeType.includes("fbx")) return "fbx";
  if (mimeType.includes("obj")) return "obj";
  if (mimeType.includes("stl")) return "stl";
  if (mimeType.includes("usdz")) return "usdz";
  return "glb";
};

const writeMediaBytes = async (
  workspaceRoot: string,
  rel: string,
  bytes: Uint8Array,
): Promise<void> => {
  const abs = resolveInRoot(workspaceRoot, rel);
  await mkdir(dirname(abs), { recursive: true });
  await writeFile(abs, bytes);
};

const writeUrlPointer = async (
  workspaceRoot: string,
  rel: string,
  url: string,
  jobId?: string,
): Promise<void> => {
  const abs = resolveInRoot(workspaceRoot, rel);
  await mkdir(dirname(abs), { recursive: true });
  await writeFile(
    abs,
    `${JSON.stringify({ url, ...(jobId ? { jobId } : {}) }, null, 2)}\n`,
    "utf8",
  );
};

/**
 * P3-6 platform-agnostic video task.
 * Unsupported / quota → skipped (never invent fake video bytes).
 */
export const fulfillVideoGenerationTask = async (opts: {
  query: string;
  workspaceRoot: string;
  taskId: string;
  llm: LlmClient;
  signal?: AbortSignal;
  /** Video aspect ratio hint (TokenHub `aspect_ratio`, e.g. `16:9`). */
  size?: string;
  onProgress?: (event: MediaProgressEvent) => void;
}): Promise<MediaTaskOutcome> => {
  if (typeof opts.llm.generateVideo !== "function") {
    return {
      status: "skipped",
      reason: "unsupported",
      detail: "LLM provider does not implement generateVideo",
      finalAnswer: "当前 LLM 未实现生视频（需 Hunyuan/TokenHub hy-video）。已跳过，未写入假视频。",
    };
  }
  try {
    const mediaOpts: MediaGenerationOptions = {
      ...(opts.signal ? { signal: opts.signal } : {}),
      ...(opts.size ? { size: opts.size } : {}),
      ...(opts.onProgress ? { onProgress: opts.onProgress } : {}),
    };
    const media = await opts.llm.generateVideo(opts.query, mediaOpts);
    const ext = extensionForVideo(media.mimeType, media.url);
    if (media.bytes && media.bytes.byteLength > 0) {
      const path = `artifacts/${opts.taskId}/video.${ext}`;
      await writeMediaBytes(opts.workspaceRoot, path, media.bytes);
      return {
        status: "completed",
        path,
        finalAnswer: `已生成视频并写入工作区：\`${path}\`${media.jobId ? `（job ${media.jobId}）` : ""}`,
        ...(media.jobId ? { jobId: media.jobId } : {}),
      };
    }
    if (media.url) {
      const path = `artifacts/${opts.taskId}/video-url.json`;
      await writeUrlPointer(opts.workspaceRoot, path, media.url, media.jobId);
      return {
        status: "completed",
        path,
        finalAnswer: `已生成视频（URL 指针）：\`${path}\``,
        ...(media.jobId ? { jobId: media.jobId } : {}),
      };
    }
    return {
      status: "skipped",
      reason: "error",
      detail: "empty media result",
      finalAnswer: "生视频返回空结果，已跳过。",
    };
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    if (isQuotaError(error)) {
      return {
        status: "skipped",
        reason: "quota",
        detail,
        finalAnswer: `生视频额度/开通不可用，已跳过（fail-closed）：${detail}`,
      };
    }
    return {
      status: "skipped",
      reason: "error",
      detail,
      finalAnswer: `生视频失败，已跳过：${detail}`,
    };
  }
};

/**
 * P3-6 platform-agnostic 3D task.
 * Unsupported / quota → skipped (never invent fake meshes).
 */
export const fulfill3DGenerationTask = async (opts: {
  query: string;
  workspaceRoot: string;
  taskId: string;
  llm: LlmClient;
  signal?: AbortSignal;
  onProgress?: (event: MediaProgressEvent) => void;
}): Promise<MediaTaskOutcome> => {
  if (typeof opts.llm.generate3D !== "function") {
    return {
      status: "skipped",
      reason: "unsupported",
      detail: "LLM provider does not implement generate3D",
      finalAnswer: "当前 LLM 未实现生3D（需 Hunyuan/TokenHub hy-3d）。已跳过，未写入假模型。",
    };
  }
  try {
    const mediaOpts: MediaGenerationOptions = {
      ...(opts.signal ? { signal: opts.signal } : {}),
      ...(opts.onProgress ? { onProgress: opts.onProgress } : {}),
    };
    const media = await opts.llm.generate3D(opts.query, mediaOpts);
    const ext = extensionFor3D(media.mimeType, media.url);
    if (media.bytes && media.bytes.byteLength > 0) {
      const path = `artifacts/${opts.taskId}/model.${ext}`;
      await writeMediaBytes(opts.workspaceRoot, path, media.bytes);
      return {
        status: "completed",
        path,
        finalAnswer: `已生成 3D 模型并写入工作区：\`${path}\`${media.jobId ? `（job ${media.jobId}）` : ""}`,
        ...(media.jobId ? { jobId: media.jobId } : {}),
      };
    }
    if (media.url) {
      const path = `artifacts/${opts.taskId}/model-url.json`;
      await writeUrlPointer(opts.workspaceRoot, path, media.url, media.jobId);
      return {
        status: "completed",
        path,
        finalAnswer: `已生成 3D 模型（URL 指针）：\`${path}\``,
        ...(media.jobId ? { jobId: media.jobId } : {}),
      };
    }
    return {
      status: "skipped",
      reason: "error",
      detail: "empty media result",
      finalAnswer: "生3D返回空结果，已跳过。",
    };
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    if (isQuotaError(error)) {
      return {
        status: "skipped",
        reason: "quota",
        detail,
        finalAnswer: `生3D额度/开通不可用，已跳过（fail-closed）：${detail}`,
      };
    }
    return {
      status: "skipped",
      reason: "error",
      detail,
      finalAnswer: `生3D失败，已跳过：${detail}`,
    };
  }
};
