import type { ChatResponse } from "../shared/ipc-protocol.js";

type Plan = NonNullable<ChatResponse["plan"]>;
const stances = {
  support: "支持",
  conditional: "有条件支持",
  challenge: "有异议",
  uncertain: "证据不足",
};
const statuses = {
  completed: "已验收",
  blocked: "受阻",
  replan: "需重规划",
  failed: "失败",
  skipped: "已跳过",
};

export const formatPlanMessage = (plan: Plan): string => {
  const { judgment, steps } = plan;
  const numbered = new Map(steps.map((step, i) => [step.id, i + 1]));
  const tracked = !plan.advisoryOnly && steps.some((step) => step.status);
  const passed = steps.filter((step) => step.status === "completed" && step.accepted).length;
  const delivery = {
    verified: "交付已核实",
    unverified: "交付未独立核实",
    contradicted: "交付核验失败",
  };
  const heading = tracked
    ? `任务地图 · 节点已验收 ${passed}/${steps.length}` +
      (plan.delivery ? " · " + delivery[plan.delivery] : "")
    : plan.advisoryOnly
      ? "计划草案 · 仅供参考"
      : "执行计划";
  const lines = [`【${heading}】${plan.goal}`];
  if (judgment) {
    const points = [
      `判断 · ${stances[judgment.stance]}`,
      judgment.facts[0] && `依据：${judgment.facts[0]}`,
      judgment.assumptions[0] && `待验证：${judgment.assumptions[0]}`,
      judgment.objections[0] && `异议：${judgment.objections[0]}`,
      judgment.alternatives[0] && `备选：${judgment.alternatives[0]}`,
    ];
    lines.push(points.filter(Boolean).join(" · "));
  }
  for (const [i, step] of steps.entries()) {
    const label =
      !step.status || (step.status === "completed" && !step.accepted)
        ? "未验收"
        : statuses[step.status];
    const deps = step.dependencies?.map((id) => numbered.get(id) ?? id).join("、");
    const details = [
      deps && `依赖：${deps}`,
      `验收：${step.acceptance}`,
      step.verification === "tool" && "需工具证据",
      tracked && step.repairMethod && (step.repairMethod === "local" ? "本地修复" : "模型修订"),
      !tracked && step.blockedIf && `暂停条件：${step.blockedIf}`,
      !tracked && step.replanIf && `重规划条件：${step.replanIf}`,
    ];
    const reason = tracked && step.detail ? ` · ${step.detail}` : "";
    lines.push(
      `${i + 1}. ${tracked ? `[${label}] ` : ""}${step.title}（${details.filter(Boolean).join("，")}）${reason}`,
    );
  }
  return lines.join("\n");
};
