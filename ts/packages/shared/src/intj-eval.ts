/** 只消费最终答复、独立标注和实际调度记录。缺少观测时不推断模型表现。 */
export interface IntjEvalInput {
  finalAnswer: string;
  assumptions?: readonly string[];
  /** 来自评测集的假设。一个字符串数组表示同一假设的等价说法。 */
  expectedAssumptions?: readonly (string | readonly string[])[];
  steps?: readonly { id: string; dependencies: readonly string[] }[];
  /** 按实际发生顺序，每节点一条终态。省略表示未观测调度，[] 表示未执行任何节点。 */
  events?: readonly IntjEvalEvent[];
  /** 整轮执行结果。无任务地图时必须显式提供才能评估收束。 */
  completed?: boolean;
}

export interface IntjEvalEvent {
  id: string;
  status: "completed" | "blocked" | "replan" | "failed" | "skipped";
  /** 由执行器确认验收通过，不能从最终答复中推断。 */
  accepted?: boolean;
}

export interface IntjMetric {
  numerator: number;
  denominator: number;
  rate: number | null;
}

export interface IntjEvalReport {
  runs: number;
  fillerRatio: IntjMetric;
  assumptionRecall: IntjMetric;
  planAdherence: IntjMetric;
  taskClosure: IntjMetric;
  blockedRuns: number;
  replanRuns: number;
}

const metric = (numerator = 0, denominator = 0): IntjMetric => ({
  numerator,
  denominator,
  rate: denominator ? numerator / denominator : null,
});

// 保守估计开头和结尾的独立寒暄。正文、引文、代码中的词语不单独扣分。
// 以非空白 Unicode 码点（含标点）为单位，不等同于模型的 token 计费。
const opening =
  /^(?:你好|您好|好的|当然(?:可以)?|没问题|好问题|这是个好问题|很高兴为[你您](?:解答|解释|服务)|感谢[你您]的提问|hello|hi|sure|of course|absolutely|great question|happy to help|thanks for asking)[ \t]*(?:[，。！：,.!:]+|\r?\n|$)/iu;
const closing =
  /(?:^|(?<=[。！？.!?\n]))[ \t]*(?:希望(?:这些|以上内容|这)?(?:能)?对[你您]有帮助|希望能帮到[你您]|(?:i )?hope this helps|let me know if you have any questions)[。！.!]*$/iu;

const filler = (answer: string): IntjMetric => {
  const total = [...answer.replace(/\s/gu, "")].length;
  let body = answer.trim();
  let prefix = opening.exec(body);
  while (prefix) {
    body = body.slice(prefix[0].length).trimStart();
    prefix = opening.exec(body);
  }
  const remaining = [...body.replace(closing, "").replace(/\s/gu, "")].length;
  return metric(total - remaining, total);
};

// 严格匹配独立标注，保留否定词、正负号等含义。交叠的别名组只计一次。
const normalize = (value: string): string =>
  value
    .normalize("NFKC")
    .toLowerCase()
    .trim()
    .replace(/\s+/gu, " ")
    .replace(/[。.!?]+$/u, "");

const assumptionRecall = (input: IntjEvalInput): IntjMetric => {
  const labels: Set<string>[] = [];
  for (const ref of input.expectedAssumptions ?? []) {
    const aliases = new Set((typeof ref === "string" ? [ref] : ref).map(normalize).filter(Boolean));
    if (!aliases.size) continue;
    for (let i = labels.length - 1; i >= 0; i--) {
      const previous = labels[i]!;
      if (![...previous].some((label) => aliases.has(label))) continue;
      for (const label of previous) aliases.add(label);
      labels.splice(i, 1);
    }
    labels.push(aliases);
  }
  const found = new Set(input.assumptions?.map(normalize));
  return metric(
    labels.filter((group) => [...group].some((s) => found.has(s))).length,
    labels.length,
  );
};

const execution = ({ steps, events, completed }: IntjEvalInput) => {
  if (!steps?.length) {
    return {
      planAdherence: metric(),
      taskClosure:
        completed === undefined ? metric() : metric(Number(completed && !events?.length), 1),
    };
  }
  if (!events) return { planAdherence: metric(), taskClosure: metric() };

  // 同层节点可以任意顺序完成。乱序节点不因后来补齐依赖而追认。
  const plan = new Map(steps.map((step) => [step.id, step]));
  const seen = new Set<string>();
  const accepted = new Set<string>();
  let valid = plan.size === steps.length && steps.every((step) => !!step.id.trim());
  for (const event of events) {
    const step = plan.get(event.id);
    if (!step || seen.has(event.id)) {
      valid = false;
      continue;
    }
    seen.add(event.id);
    if (event.status !== "completed" || event.accepted !== true) continue;
    if (step.dependencies.every((id) => accepted.has(id))) accepted.add(step.id);
  }
  const closed = valid && accepted.size === steps.length && completed !== false;
  return {
    planAdherence: metric(accepted.size, steps.length),
    taskClosure: metric(Number(closed), 1),
  };
};

export const evaluateIntjRun = (input: IntjEvalInput): IntjEvalReport => ({
  runs: 1,
  fillerRatio: filler(input.finalAnswer),
  assumptionRecall: assumptionRecall(input),
  ...execution(input),
  blockedRuns: Number(input.events?.some((event) => event.status === "blocked") ?? false),
  replanRuns: Number(input.events?.some((event) => event.status === "replan") ?? false),
});

/** 按字符、假设、节点、任务各自的总分母聚合，未标注样本不影响对应指标。 */
export const evaluateIntjBatch = (inputs: readonly IntjEvalInput[]): IntjEvalReport => {
  const report: IntjEvalReport = {
    runs: inputs.length,
    fillerRatio: metric(),
    assumptionRecall: metric(),
    planAdherence: metric(),
    taskClosure: metric(),
    blockedRuns: 0,
    replanRuns: 0,
  };
  for (const input of inputs) {
    const row = evaluateIntjRun(input);
    report.blockedRuns += row.blockedRuns;
    report.replanRuns += row.replanRuns;
    for (const key of [
      "fillerRatio",
      "assumptionRecall",
      "planAdherence",
      "taskClosure",
    ] as const) {
      report[key] = metric(
        report[key].numerator + row[key].numerator,
        report[key].denominator + row[key].denominator,
      );
    }
  }
  return report;
};
