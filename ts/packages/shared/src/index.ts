/**
 * 跨包工具
 *
 * 当前内容：
 *   - env.ts：仓库根 .env / .env.local 自动加载 + LLM 环境摘要
 *
 * 后续将放置：
 *   - 通用工具函数（深拷贝、debounce、retry 等）
 *   - 通用错误基类
 *   - 通用 logger 接口
 *   - traceId 生成器
 */

export * from "./env.js";
export * from "./auth-context.js";
export * from "./credential-ring.js";
export * from "./agent-prompt.js";
export * from "./workspace-config.js";
export * from "./self-consistency.js";
export * from "./persona-config.js";
export * from "./task-eval.js";
export * from "./longrun-eval.js";
export * from "./longrun-scenarios.js";
export * from "./product-behavior.js";
export * from "./capability-matrix.js";
export * from "./trait-scenarios.js";
export * from "./trait-eval.js";
export * from "./intj-eval.js";
export * from "./claim-logic.js";
export * from "./calculation-receipt.js";
export * from "./constraint-solver.js";
export * from "./delivery-verifier.js";
export * from "./independent-judgment.js";
export * from "./numeric-verifier.js";

export const __sharedPlaceholder = true;
