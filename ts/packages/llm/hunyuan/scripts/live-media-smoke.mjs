/**
 * Live TokenHub hy-video / hy-3d smoke (requires HUNYUAN_API_KEY + postpay).
 * Usage (from repo): node packages/llm/hunyuan/scripts/live-media-smoke.mjs
 */
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadOpenintjEnv } from "@openintj/shared";
import { HunyuanClient } from "../dist/client.js";

const here = dirname(fileURLToPath(import.meta.url));
loadOpenintjEnv({ startDir: resolve(here, "../../../../../"), log: "short" });

const key = process.env.HUNYUAN_API_KEY?.trim();
if (!key) {
  console.error("FAIL: HUNYUAN_API_KEY missing after env load");
  process.exit(2);
}

const client = new HunyuanClient();
console.log(
  JSON.stringify({
    available: client.isAvailable,
    baseUrl: client.config.baseUrl,
    model: client.config.model,
  }),
);

const summarize = (label, result, err) => {
  if (err) {
    console.error(`[${label}] FAIL`, err instanceof Error ? err.message : String(err));
    return false;
  }
  console.log(
    `[${label}] OK`,
    JSON.stringify({
      mimeType: result.mimeType,
      jobId: result.jobId,
      hasUrl: Boolean(result.url),
      bytes: result.bytes?.byteLength ?? 0,
      urlHost: result.url ? new URL(result.url).host : undefined,
    }),
  );
  return true;
};

const run = async () => {
  const started = Date.now();
  const [videoSettled, meshSettled] = await Promise.allSettled([
    client.generateVideo("一只橘猫在窗台上晒太阳，镜头缓慢推进，阳光柔和", {
      pollIntervalMs: 4_000,
      timeoutMs: 600_000,
      size: "16:9",
    }),
    client.generate3D("一只简约风格的坐姿橘猫，低多边形，干净背景", {
      pollIntervalMs: 4_000,
      timeoutMs: 600_000,
    }),
  ]);

  const videoOk =
    videoSettled.status === "fulfilled"
      ? summarize("video", videoSettled.value)
      : summarize("video", null, videoSettled.reason);
  const meshOk =
    meshSettled.status === "fulfilled"
      ? summarize("3d", meshSettled.value)
      : summarize("3d", null, meshSettled.reason);

  console.log(
    JSON.stringify({
      elapsedMs: Date.now() - started,
      videoOk,
      meshOk,
    }),
  );
  process.exit(videoOk && meshOk ? 0 : 1);
};

run().catch((e) => {
  console.error("FATAL", e);
  process.exit(1);
});
