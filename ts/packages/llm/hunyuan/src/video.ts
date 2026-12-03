/**
 * P3-6 / RFC-025: TokenHub Hunyuan video generation (async submit + poll).
 * POST /v1/wand/hunyuan-video/generation → GET /v1/wand/hunyuan-video/tasks/{id}
 */
import { AgentError, ErrorCode, type MediaGenerationResult } from "@openintj/core";

export const HUNYUAN_VIDEO_MODEL = "hy-video-v1.5";
export const HUNYUAN_VIDEO_DEFAULT_POLL_MS = 4_000;
export const HUNYUAN_VIDEO_DEFAULT_TIMEOUT_MS = 300_000;

interface SubmitEnvelope {
  task_id?: string;
  created?: number;
  request_id?: string;
  status?: string;
  error?: { code?: string; message?: string };
  code?: string;
  message?: string;
}

interface TaskEnvelope {
  task_id?: string;
  status?: string;
  videos?: Array<{ url?: string; audio_url?: string }>;
  error?: { code?: string; message?: string } | null;
  request_id?: string;
}

const sleep = (ms: number, signal?: AbortSignal): Promise<void> =>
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

const billingMessage = (status: number, message: string): string => {
  if (status === 402 || status === 403) {
    return `Hunyuan 生视频失败 (${status}): 未开通 hy-video 后付费或无额度。请到 TokenHub 控制台开通：https://console.cloud.tencent.com/tokenhub/inference — ${message}`;
  }
  return `Hunyuan 生视频失败 (${status}): ${message}`;
};

export const generateHunyuanVideo = async (opts: {
  apiKey: string;
  baseUrl: string;
  prompt: string;
  model?: string;
  aspectRatio?: string;
  pollIntervalMs?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  onProgress?: (event: {
    kind: "video";
    stage: "submitted" | "polling" | "downloading" | "done";
    status?: string;
    jobId?: string;
    elapsedMs: number;
  }) => void;
}): Promise<MediaGenerationResult> => {
  const prompt = opts.prompt.trim();
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  if (!opts.apiKey) {
    throw new AgentError({
      code: ErrorCode.CONFIG_MISSING,
      message: "Hunyuan 生视频不可用: missing API key",
      retriable: false,
      details: { provider: "hunyuan-video" },
    });
  }
  if (!prompt) {
    throw new AgentError({
      code: ErrorCode.VALIDATION_ERROR,
      message: "Hunyuan 生视频需要非空 prompt",
      retriable: false,
    });
  }
  if (typeof fetchImpl !== "function") {
    throw new AgentError({
      code: ErrorCode.CONFIG_MISSING,
      message: "Hunyuan 生视频不可用: fetch unavailable",
      retriable: false,
    });
  }

  const base = opts.baseUrl.replace(/\/$/, "");
  const model = opts.model ?? HUNYUAN_VIDEO_MODEL;
  const pollMs = opts.pollIntervalMs ?? HUNYUAN_VIDEO_DEFAULT_POLL_MS;
  const timeoutMs = opts.timeoutMs ?? HUNYUAN_VIDEO_DEFAULT_TIMEOUT_MS;
  const started = Date.now();

  const submitRes = await fetchImpl(`${base}/wand/hunyuan-video/generation`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${opts.apiKey}`,
    },
    body: JSON.stringify({
      model,
      prompt,
      aspect_ratio: opts.aspectRatio ?? "16:9",
    }),
    ...(opts.signal ? { signal: opts.signal } : {}),
  });
  const submitText = await submitRes.text();
  let submitBody: SubmitEnvelope = {};
  try {
    submitBody = JSON.parse(submitText) as SubmitEnvelope;
  } catch {
    submitBody = {};
  }
  if (!submitRes.ok || submitBody.status === "failed" || !submitBody.task_id) {
    const message =
      submitBody.error?.message ??
      submitBody.message ??
      (submitText.slice(0, 200) || "submit failed");
    throw new AgentError({
      code:
        submitRes.status === 401 || submitRes.status === 402 || submitRes.status === 403
          ? ErrorCode.CONFIG_MISSING
          : ErrorCode.INTERNAL_ERROR,
      message: billingMessage(submitRes.status, message),
      retriable: submitRes.status === 429 || submitRes.status >= 500,
      details: {
        provider: "hunyuan-video",
        status: submitRes.status,
        code: submitBody.error?.code ?? submitBody.code,
      },
    });
  }

  const taskId = submitBody.task_id;
  opts.onProgress?.({
    kind: "video",
    stage: "submitted",
    status: submitBody.status ?? "submitted",
    jobId: taskId,
    elapsedMs: Date.now() - started,
  });
  for (;;) {
    if (opts.signal?.aborted) {
      throw new AgentError({
        code: ErrorCode.EXECUTION_FAILED,
        message: "Hunyuan 生视频已取消",
        retriable: false,
        details: { provider: "hunyuan-video", jobId: taskId },
      });
    }
    if (Date.now() - started >= timeoutMs) {
      throw new AgentError({
        code: ErrorCode.TIMEOUT,
        message: `Hunyuan 生视频超时 (${timeoutMs}ms) task=${taskId}`,
        retriable: true,
        details: { provider: "hunyuan-video", jobId: taskId },
      });
    }

    const pollRes = await fetchImpl(
      `${base}/wand/hunyuan-video/tasks/${encodeURIComponent(taskId)}`,
      {
        method: "GET",
        headers: { Authorization: `Bearer ${opts.apiKey}` },
        ...(opts.signal ? { signal: opts.signal } : {}),
      },
    );
    const pollText = await pollRes.text();
    let task: TaskEnvelope = {};
    try {
      task = JSON.parse(pollText) as TaskEnvelope;
    } catch {
      task = {};
    }
    if (!pollRes.ok) {
      throw new AgentError({
        code: ErrorCode.INTERNAL_ERROR,
        message: `Hunyuan 生视频轮询失败 (${pollRes.status}): ${pollText.slice(0, 200)}`,
        retriable: pollRes.status === 429 || pollRes.status >= 500,
        details: { provider: "hunyuan-video", status: pollRes.status, jobId: taskId },
      });
    }

    const status = task.status ?? "";
    opts.onProgress?.({
      kind: "video",
      stage: status === "succeeded" ? "downloading" : "polling",
      status: status || "polling",
      jobId: taskId,
      elapsedMs: Date.now() - started,
    });
    if (status === "succeeded") {
      const url = task.videos?.find((v) => v.url?.trim())?.url?.trim();
      if (!url) {
        throw new AgentError({
          code: ErrorCode.INTERNAL_ERROR,
          message: "Hunyuan 生视频成功但缺少 videos[].url",
          retriable: true,
          details: { provider: "hunyuan-video", jobId: taskId },
        });
      }
      try {
        const mediaRes = await fetchImpl(url, {
          ...(opts.signal ? { signal: opts.signal } : {}),
        });
        if (mediaRes.ok) {
          const bytes = new Uint8Array(await mediaRes.arrayBuffer());
          opts.onProgress?.({
            kind: "video",
            stage: "done",
            status: "succeeded",
            jobId: taskId,
            elapsedMs: Date.now() - started,
          });
          return { mimeType: "video/mp4", url, bytes, jobId: taskId };
        }
      } catch {
        // URL-only is still a valid MediaGenerationResult.
      }
      opts.onProgress?.({
        kind: "video",
        stage: "done",
        status: "succeeded",
        jobId: taskId,
        elapsedMs: Date.now() - started,
      });
      return { mimeType: "video/mp4", url, jobId: taskId };
    }
    if (status === "failed") {
      throw new AgentError({
        code: ErrorCode.EXECUTION_FAILED,
        message: `Hunyuan 生视频任务失败: ${task.error?.message ?? "unknown"}`,
        retriable: false,
        details: { provider: "hunyuan-video", jobId: taskId, code: task.error?.code },
      });
    }
    // queued / running / unknown → keep polling
    await sleep(pollMs, opts.signal);
  }
};
