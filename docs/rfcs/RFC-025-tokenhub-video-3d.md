# RFC-025: TokenHub Video / 3D Generation

- **Status:** Accepted (Wave 3 / P3-6)
- **Date:** 2026-11-30
- **Extends:** P2-6 `LlmClient.generateVideo?/generate3D?`, Hunyuan image pattern
- **P3:** P3-6

## Motivation

P2-6 locked the contract (`generateVideo` / `generate3D` + poll helper) but left TokenHub live calls unimplemented. Image already uses TokenHub wand endpoints; video and 3D are async jobs that must poll and must **not** invent bytes when the product is closed or quota is exhausted.

## Decision

1. **Video:** `POST /v1/wand/hunyuan-video/generation` (`hy-video-v1.5`) → poll `GET /v1/wand/hunyuan-video/tasks/{task_id}` until `succeeded` / `failed`.
2. **3D:** `POST /v1/api/3d/submit` (`hy-3d-3.1` default) → poll `POST /v1/api/3d/query` until `completed` / `failed`.
3. **Client:** `HunyuanClient.generateVideo` / `generate3D` return `MediaGenerationResult` (`url` and bytes when downloadable).
4. **Wrapper:** `StrictLlmWrapper` forwards media methods only when the inner client implements them.
5. **Hosts:** CLI / server / desktop short-circuit on conservative intent detectors; write artifacts under `artifacts/{taskId}/`.
6. **Skip gate:** missing method → `skipped/unsupported`; HTTP 402/403 or “未开通/额度” → `skipped/quota`. Never write fake mp4/glb as success.
7. **Models:** override via `HUNYUAN_VIDEO_MODEL` / `HUNYUAN_3D_MODEL`.

## Non-goals

- Image-to-video / multi-view 3D UI
- Billing console automation
- Treating mock LLM video bytes as live proof

## Evidence / landing

- `ts/packages/llm/hunyuan/src/video.ts`, `three-d.ts`
- `fulfillVideoGenerationTask` / `fulfill3DGenerationTask`
- Unit tests with mocked TokenHub
- Capability matrix: `video_generation` / `mesh_generation` = `opt_in` on all hosts

## Live gate

Real calls require TokenHub postpay for hy-video / hy-3d. CI remains mock-only.
