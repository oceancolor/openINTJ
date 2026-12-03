/**
 * P3-6 / RFC-025: TokenHub Hunyuan 3D generation (async submit + poll).
 * POST /v1/api/3d/submit → POST /v1/api/3d/query
 */
import { AgentError, ErrorCode, type MediaGenerationResult } from "@openintj/core";

export const HUNYUAN_3D_MODEL = "hy-3d-3.1";
export const HUNYUAN_3D_DEFAULT_POLL_MS = 4_000;
export const HUNYUAN_3D_DEFAULT_TIMEOUT_MS = 300_000;

interface SubmitEnvelope {
  id?: string;
  request_id?: string;
  object?: string;
  created_at?: number;
  status?: string;
  error?: { code?: string; message?: string };
  message?: string;
}

interface QueryEnvelope {
  id?: string;
  status?: string;
  request_id?: string;
  data?: Array<Record<string, unknown>>;
  error?: { code?: string; message?: string };
  message?: string;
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

const pickAssetUrl = (row: Record<string, unknown> | undefined): string | undefined => {
  if (!row) return undefined;
  for (const key of ["glb", "gltf", "url", "fbx", "obj", "usdz", "stl"]) {
    const v = row[key];
    if (typeof v === "string" && /^https?:\/\//i.test(v.trim())) return v.trim();
  }
  for (const v of Object.values(row)) {
    if (
      typeof v === "string" &&
      /^https?:\/\//i.test(v.trim()) &&
      /\.(glb|gltf|fbx|obj|usdz|stl)(\?|$)/i.test(v)
    ) {
      return v.trim();
    }
  }
  return undefined;
};

const mimeForUrl = (url: string): string => {
  if (/\.fbx(\?|$)/i.test(url)) return "model/fbx";
  if (/\.obj(\?|$)/i.test(url)) return "model/obj";
  if (/\.stl(\?|$)/i.test(url)) return "model/stl";
  if (/\.usdz(\?|$)/i.test(url)) return "model/vnd.usdz+zip";
  return "model/gltf-binary";
};

const billingMessage = (status: number, message: string): string => {
  if (status === 402 || status === 403) {
    return `Hunyuan 生3D失败 (${status}): 未开通 hy-3d 后付费或无额度。请到 TokenHub 控制台开通：https://console.cloud.tencent.com/tokenhub/inference — ${message}`;
  }
  return `Hunyuan 生3D失败 (${status}): ${message}`;
};

export const generateHunyuan3D = async (opts: {
  apiKey: string;
  baseUrl: string;
  prompt: string;
  model?: string;
  pollIntervalMs?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  onProgress?: (event: {
    kind: "mesh";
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
      message: "Hunyuan 生3D不可用: missing API key",
      retriable: false,
      details: { provider: "hunyuan-3d" },
    });
  }
  if (!prompt) {
    throw new AgentError({
      code: ErrorCode.VALIDATION_ERROR,
      message: "Hunyuan 生3D需要非空 prompt",
      retriable: false,
    });
  }
  if (typeof fetchImpl !== "function") {
    throw new AgentError({
      code: ErrorCode.CONFIG_MISSING,
      message: "Hunyuan 生3D不可用: fetch unavailable",
      retriable: false,
    });
  }

  const base = opts.baseUrl.replace(/\/$/, "");
  const model = opts.model ?? HUNYUAN_3D_MODEL;
  const pollMs = opts.pollIntervalMs ?? HUNYUAN_3D_DEFAULT_POLL_MS;
  const timeoutMs = opts.timeoutMs ?? HUNYUAN_3D_DEFAULT_TIMEOUT_MS;
  const started = Date.now();

  const submitRes = await fetchImpl(`${base}/api/3d/submit`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${opts.apiKey}`,
    },
    body: JSON.stringify({ model, prompt }),
    ...(opts.signal ? { signal: opts.signal } : {}),
  });
  const submitText = await submitRes.text();
  let submitBody: SubmitEnvelope = {};
  try {
    submitBody = JSON.parse(submitText) as SubmitEnvelope;
  } catch {
    submitBody = {};
  }
  if (!submitRes.ok || !submitBody.id) {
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
      details: { provider: "hunyuan-3d", status: submitRes.status },
    });
  }

  const jobId = submitBody.id;
  opts.onProgress?.({
    kind: "mesh",
    stage: "submitted",
    status: "submitted",
    jobId,
    elapsedMs: Date.now() - started,
  });
  for (;;) {
    if (opts.signal?.aborted) {
      throw new AgentError({
        code: ErrorCode.EXECUTION_FAILED,
        message: "Hunyuan 生3D已取消",
        retriable: false,
        details: { provider: "hunyuan-3d", jobId },
      });
    }
    if (Date.now() - started >= timeoutMs) {
      throw new AgentError({
        code: ErrorCode.TIMEOUT,
        message: `Hunyuan 生3D超时 (${timeoutMs}ms) id=${jobId}`,
        retriable: true,
        details: { provider: "hunyuan-3d", jobId },
      });
    }

    const queryRes = await fetchImpl(`${base}/api/3d/query`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${opts.apiKey}`,
      },
      body: JSON.stringify({ model, id: jobId }),
      ...(opts.signal ? { signal: opts.signal } : {}),
    });
    const queryText = await queryRes.text();
    let task: QueryEnvelope = {};
    try {
      task = JSON.parse(queryText) as QueryEnvelope;
    } catch {
      task = {};
    }
    if (!queryRes.ok) {
      throw new AgentError({
        code: ErrorCode.INTERNAL_ERROR,
        message: `Hunyuan 生3D轮询失败 (${queryRes.status}): ${queryText.slice(0, 200)}`,
        retriable: queryRes.status === 429 || queryRes.status >= 500,
        details: { provider: "hunyuan-3d", status: queryRes.status, jobId },
      });
    }

    const status = task.status ?? "";
    opts.onProgress?.({
      kind: "mesh",
      stage: status === "completed" ? "downloading" : "polling",
      status: status || "polling",
      jobId,
      elapsedMs: Date.now() - started,
    });
    if (status === "completed") {
      const url = pickAssetUrl(task.data?.[0]);
      if (!url) {
        throw new AgentError({
          code: ErrorCode.INTERNAL_ERROR,
          message: "Hunyuan 生3D成功但缺少模型 URL",
          retriable: true,
          details: { provider: "hunyuan-3d", jobId },
        });
      }
      const mimeType = mimeForUrl(url);
      try {
        const mediaRes = await fetchImpl(url, {
          ...(opts.signal ? { signal: opts.signal } : {}),
        });
        if (mediaRes.ok) {
          const bytes = new Uint8Array(await mediaRes.arrayBuffer());
          opts.onProgress?.({
            kind: "mesh",
            stage: "done",
            status: "completed",
            jobId,
            elapsedMs: Date.now() - started,
          });
          return { mimeType, url, bytes, jobId };
        }
      } catch {
        /* URL-only ok */
      }
      opts.onProgress?.({
        kind: "mesh",
        stage: "done",
        status: "completed",
        jobId,
        elapsedMs: Date.now() - started,
      });
      return { mimeType, url, jobId };
    }
    if (status === "failed") {
      throw new AgentError({
        code: ErrorCode.EXECUTION_FAILED,
        message: `Hunyuan 生3D任务失败: ${task.error?.message ?? task.message ?? "unknown"}`,
        retriable: false,
        details: { provider: "hunyuan-3d", jobId },
      });
    }
    await sleep(pollMs, opts.signal);
  }
};
