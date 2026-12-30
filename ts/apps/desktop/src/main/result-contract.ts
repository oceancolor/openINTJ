/**
 * An answer key must come from the request alone. Never use a model-authored
 * plan, example, evidence, or step title to derive the values. These parsers
 * consume the whole problem or defer to the "unverified" path.
 */
export interface ExpectedOutput {
  label: string;
  answer: string;
  evidence: string;
}

const count = (s: string) =>
  /^\d+$/u.test(s) ? Number(s) : "零一二三四五六七八九十".indexOf(s.replace("两", "二"));
const field = (label: string, value: string, evidence: string): ExpectedOutput => ({
  label,
  answer: label + "=" + value,
  evidence,
});

function coordinates(text: string) {
  const m =
    /^点([A-Za-z])的坐标(?:为|是)\((-?\d{1,9}),(-?\d{1,9})\)。先求\1关于([xyXY])轴的(镜像点|对称点)，再从\5((?:向[上下左右]平移\d{1,9}个单位)(?:、向[上下左右]平移\d{1,9}个单位){0,3})求(终点|最终坐标)。请?(?:把两个结果)?(?:依次)?(?:写成|写出|给出|按)“\5=\(x,y\)，\7=\(x,y\)”(?:交付)?(?:，坐标用阿拉伯数字)?。?$/u.exec(
      text,
    );
  if (!m) return;
  const axis = m[4]!.toLowerCase();
  let x = Number(m[2]) * (axis === "y" ? -1 : 1);
  let y = Number(m[3]) * (axis === "x" ? -1 : 1);
  const pair = () => "(" + x + "," + y + ")";
  const first = field(
    m[5]!,
    pair(),
    "关于" + axis + "轴反射，仅改变" + (axis === "x" ? "纵" : "横") + "坐标的符号",
  );
  for (const [, direction, n] of m[6]!.matchAll(/向([上下左右])平移(\d+)个单位/gu)) {
    if (direction === "左" || direction === "右") x += direction === "左" ? -Number(n) : Number(n);
    else y += direction === "下" ? -Number(n) : Number(n);
  }
  return [first, field(m[7]!, pair(), first.answer + "，" + m[6])];
}

function sequence(text: string) {
  const m =
    /^(?:输入)?序列(?:为|是|：)([\p{Script=Han}A-Za-z0-9](?:、[\p{Script=Han}A-Za-z0-9]){2,63})。先(?:去掉|删除|移除)首尾(?:两项|各一项|各一个字符)，(?:连写|拼接)中间(?:剩下)?的(?:字|字符|项)，再(?:将|把)(?:这个)?中间结果(?:倒序|反转|逆序)。按“(中间|中间结果|剩余)=(?:…|\.{3})，(倒序|逆序|反转)=(?:…|\.{3})”(?:交付|输出)(?:两项结果)?(?:，不用工具)?。?$/u.exec(
      text,
    );
  if (!m) return;
  const kept = m[1]!.split("、").slice(1, -1);
  const first = field(m[2]!, kept.join(""), "去掉首尾各一项，保留" + kept.length + "项");
  return [first, field(m[3]!, [...kept].reverse().join(""), "逆序排列" + first.answer)];
}

function ranking(text: string) {
  const m =
    /^([一二两三四五六七八九十]|\d{1,2})名选手的成绩为([^。]+)。先按分数(从高到低|从低到高)连写([一二两三四五六七八九十]|\d{1,2})个代号，再把前([一二两三四五六七八九十]|\d{1,2})名按名次换成各自的队名并连写。对应关系为([^。]+)。(?:两项结果)?按“(排名|顺序)=\4个代号，(入围|队名)=\5个队名”(?:交付|输出)。?$/u.exec(
      text,
    );
  if (!m) return;
  const n = count(m[1]!);
  const top = count(m[5]!);
  if (n < 2 || top < 1 || top > n || count(m[4]!) !== n) return;
  const scores = new Map<string, number>();
  const teams = new Map<string, string>();
  for (const pair of m[2]!.split("、")) {
    const p = /^([A-Za-z])得(-?\d{1,8})分$/u.exec(pair);
    if (!p || scores.has(p[1]!)) return;
    scores.set(p[1]!, Number(p[2]));
  }
  for (const pair of m[6]!.split("、")) {
    const p = /^([A-Za-z])代表([\p{Script=Han}]{1,8})$/u.exec(pair);
    if (!p || !scores.has(p[1]!) || teams.has(p[1]!)) return;
    teams.set(p[1]!, p[2]!);
  }
  if (teams.size !== n || scores.size !== n || new Set(scores.values()).size !== n) return;
  const order = [...scores.keys()].sort(
    (a, b) => (scores.get(a)! - scores.get(b)!) * (m[3] === "从高到低" ? -1 : 1),
  );
  return [
    field(m[7]!, order.join(""), order.map((id) => id + "得" + scores.get(id) + "分").join("、")),
    field(
      m[8]!,
      order
        .slice(0, top)
        .map((id) => teams.get(id))
        .join(""),
      "按排名映射前" + top + "名的队名",
    ),
  ];
}

function selection(text: string) {
  const m =
    /^(?:原定([\p{Script=Han}]{2,6})已售罄，)?([^。]+)。需要恰好([1-9]\d{0,8})([张本件个支枚瓶])，只能买一种整([包盒箱袋])([\p{Script=Han}])。先排除不可行项，再按“选X\6，买N\5”给出唯一解(?:，N用阿拉伯数字)?。?$/u.exec(
      text,
    );
  if (!m) return;
  const target = Number(m[3]);
  const seen = new Set<string>();
  const options = [];
  for (const clause of m[2]!.split("，")) {
    const p =
      /^([\p{Script=Han}]{1,5})([\p{Script=Han}])每([包盒箱袋])([1-9]\d{0,8})([张本件个支枚瓶])$/u.exec(
        clause,
      );
    if (!p || p[2] !== m[6] || p[3] !== m[5] || p[5] !== m[4] || seen.has(p[1]!)) return;
    seen.add(p[1]!);
    if (p[1]! + p[2] === m[1] || target % Number(p[4]) !== 0) continue;
    options.push({ name: p[1]! + p[2], quantity: target / Number(p[4]), size: p[4] });
  }
  if (options.length !== 1) return;
  const winner = options[0]!;
  const evidence = target + "/" + winner.size + "=" + winner.quantity;
  return [
    { label: "选择", answer: "选" + winner.name, evidence },
    { label: "购买", answer: "买" + winner.quantity + m[5], evidence },
  ];
}

function qualification(text: string) {
  const m =
    /^报名的(\d{1,8})人中有(\d{1,8})人(?:退赛|弃赛)，其余人都参加(初赛|复赛|比赛)。\3参赛者中恰好([一二两三四五六七八九十]|\d{1,4})分之([一二两三四五六七八九十]|\d{1,4})晋级。先算实际参赛人数，再据此算晋级人数。两项结果按“(参赛|参赛人数)=[A-Z]人，(晋级|晋级人数)=[A-Z]人”交付(?:，数字用阿拉伯数字)?。?$/u.exec(
      text,
    );
  if (!m) return;
  const n = Number(m[1]) - Number(m[2]);
  const d = count(m[4]!);
  const p = count(m[5]!);
  if (n < 0 || !d || p > d || (n * p) % d !== 0) return;
  const next = (n * p) / d;
  return [
    field(m[6]!, n + "人", m[1] + "-" + m[2] + "=" + n),
    field(m[7]!, next + "人", n + "*" + p + "/" + d + "=" + next),
  ];
}

export function expectedOutputs(query: string): ExpectedOutput[] | undefined {
  if (query.length > 1024 || /\d\s+\d/u.test(query)) return;
  const text = query
    .replace(/\s+/gu, "")
    .replaceAll("（", "(")
    .replaceAll("）", ")")
    .replace(/([0-9xy])，(?=[0-9xy-]+\))/gu, "$1,")
    .replace(/”[和、]“/gu, "，")
    .replace(
      /^(?:请)?(?:先规划再执行|按计划执行|分步执行)(?:(?:这道|以下|下面的)?(?:坐标计算|排序题|文本任务|选购题|计算题))?[。，](?:(?:不使用工具|不实际下单|只做纸面推算)[。，])*/u,
      "",
    );
  return (
    coordinates(text) ?? sequence(text) ?? ranking(text) ?? selection(text) ?? qualification(text)
  );
}

// Independent of the worker's equations. In particular, validating a/b=c
// cannot establish whether a was calculated by adding or removing stock.
export function capacityOutputs(query: string): ExpectedOutput[] | undefined {
  if (query.length > 512 || /\d\s+\d/u.test(query)) return;
  const text = query
    .replace(/\s+/gu, "")
    .replace(/^(?:请)?(?:先规划再执行|按计划执行|分步执行)[。，]/u, "")
    .replace(/”[和、]“/gu, "，");
  const m =
    /^(?:仓库|原)?有(\d{1,9})([个份件本张台枚支瓶])(?:杯子|材料|练习册|商品|产品|卡片|物品|样品)?，(?:先计算)?(?:留出|扣除|取出)(\d{1,9})\2(?:备用|的余量)?，(?:其余|再计算)每([盒组箱包袋])(?:装)?([1-9]\d{0,8})\2(?:有几\4|。先算可装数量，再算能装满几\4)。(?:请?(?:两个结果分别写成|按)“(余量|可装|可装数量|剩余)(=?)[A-Z]\2，(共|\4数|合计)(=?)[A-Z]\4”(?:交付|输出)?(?:，N用阿拉伯数字)?。?)?$/u.exec(
      text,
    );
  if (!m) return;
  const left = Number(m[1]) - Number(m[3]);
  const size = Number(m[5]);
  if (left < 0 || left % size !== 0) return;
  const amount = m[6] ?? "余量";
  const total = m[8] ?? "共";
  return [
    {
      label: amount,
      answer: amount + (m[7] ?? "") + left + m[2],
      evidence: m[1] + "-" + m[3] + "=" + left,
    },
    {
      label: total,
      answer: total + (m[9] ?? "") + left / size + m[4],
      evidence: left + "/" + size + "=" + left / size,
    },
  ];
}

// Commas inside a coordinate pair do not separate output fields.
const fragments = (answer: string) =>
  answer
    .trim()
    .replace(/[ \t]/gu, "")
    .replaceAll("（", "(")
    .replaceAll("）", ")")
    .replace(/(-?\d+)，(?=-?\d+\))/gu, "$1,")
    .split(/[，；;。\n]|,(?!-?\d+\))/u)
    .filter(Boolean);

export function compareOutputs(expected: ExpectedOutput[], answer: string, final = false) {
  const parts = fragments(answer);
  const found = expected.filter((e) => parts.includes(e.answer));
  if (parts.some((p) => !expected.some((e) => e.answer === p)))
    return "含有无法与原始任务核对的交付值";
  if (!found.length || (final && found.length !== expected.length)) return "未交付全部必需结果";
  if (
    final &&
    expected.some(
      (e, i) => i > 0 && parts.indexOf(e.answer) < parts.indexOf(expected[i - 1]!.answer),
    )
  )
    return "交付顺序不符合要求";
  return undefined;
}

// Bind by named deliverable, never by step position. A generic finalizer
// may only repeat fields already present in its accepted inputs.
export function boundOutputs(
  expected: ExpectedOutput[],
  title: string,
  acceptance: string,
  upstream: readonly { result: string }[],
) {
  if (/(?:交付|汇总|整理)结果|将结果交付/u.test(title)) {
    if (!compareOutputs(expected, upstream.map((u) => u.result).join("\n"), true)) return expected;
    return [];
  }
  const named = expected.filter((e) => acceptance.includes(e.label));
  if (named.length) return named;
  if (expected[0]?.label === "选择" && /购买数量|购买所需数量/u.test(title)) return expected;
  return expected.filter((e) => title.includes(e.label));
}

export function completionProblem(answer: string, evidence: string): string | undefined {
  for (const text of [answer, evidence]) {
    if (
      /^(?:(?:本|该)(?:节点|任务|步骤)|任务|操作|结果|工作)?(?:已经|已|全部|均已)?(?:按要求|成功)?(?:执行|处理|交付|生成|提交|计算|核对|办理)?(?:完成|完毕|成功)[。！!]?$/u.test(
        text.trim(),
      )
    )
      return "完成声明不能代替交付物";
    if (
      /^(?:已?完成|已?成功|处理完毕|已处理|已执行|已交付|已解决|已验证|已确认|已搞定|无|略|待定|未知|暂无|无依据|见上文|同上|ok|done|success|completed|n\/a|pending|todo|\.{2,}|…+|<[^<>]{1,40}>)[。.!！]?$/iu.test(
        text.trim(),
      )
    )
      return "只有完成声明或占位符，缺少实际交付或依据";
    if (
      /^(?:我|本步|当前|目前|暂时|仍然|尚)?(?:没有执行|未执行|未完成|未能完成|尚未完成|无法完成|无法执行|无法计算|无法核实|无法验证|缺少前提|缺少必要|需要重规划|执行失败|工具调用失败|假定工具成功)|(?:^|[，。；,\n])(?:因[^，。；,]{1,28})?(?:无法|不能)(?:进行|执行|计算|完成|验证|交付)|^(?:i\s+)?(?:could not|cannot|unable to|not (?:completed|executed))\b/iu.test(
        text.trim(),
      )
    )
      return "回执声明尚未完成或缺少执行前提";
  }
  return undefined;
}

// Closed-form requests require affirmative evidence. A successful prose
// answer remains possible for an open-ended request, with no proof claim.
export function requiresProof(query: string) {
  if (/(?:计算|算出|求出|核算)/u.test(query) && /\d[^\d]{1,60}\d/u.test(query)) return true;
  if (/(?:仅举例|举例说明|示例格式|格式示例|无需按|不必按|任选一种格式)/u.test(query)) return false;
  return (
    /(?:唯一解|求精确值|计算题|坐标计算|排序题|连写.{0,24}(?:倒序|逆序)|按分数从[高低]到[低高]|(?:精确计算|计算出|算出|求出|计算结果)[^。]{0,40}\d)/u.test(
      query,
    ) ||
    (/(?:写成|写出|输出|给出|交付|返回|列出|按格式)/u.test(query) &&
      /(?:[\p{Script=Han}A-Za-z_][=＝]\s*(?:[A-Z]|[（(]x[,，]y[)）]|…|\.{3}|[一二两三四五六七八九十\d]+个)|[“"「][^”"」\n]{0,128}[\p{Script=Han}][A-Z][\p{Script=Han}][^”"」\n]{0,128}[”"」])/u.test(
        query,
      ))
  );
}

// A text-only plan cannot satisfy a direct request to change external state.
// Match imperatives, excluding requests for instructions or a draft.
export function missingAction(query: string, tools: readonly string[]) {
  const clauses = query.split(/[，。；,;\n]/u);
  const actions = [
    {
      verb: /^(?:发送|发出)(?:一封|这封|该)?(?:邮件|消息|短信)|^send (?:an? )?(?:email|message)\b/iu,
      tool: /(?:^|[._:-])send(?:$|[._:-]|mail|message|email|sms)/iu,
    },
    {
      verb: /^(?:写入|保存为|创建)(?:一个|本地|这个)?文件|^write (?:a )?file\b/iu,
      tool: /(?:write|save|create|edit)[._:-]?(?:file|document)|file[._:-]?(?:write|save|create|edit)/iu,
    },
    {
      verb: /^删除(?:这个|该|本地)?文件|^delete (?:a |the )?file\b/iu,
      tool: /(?:delete|remove)[._:-]?file|file[._:-]?(?:delete|remove)/iu,
    },
  ];
  for (const clause of clauses) {
    const direct = clause
      .trim()
      .replace(
        /^(?:请)?(?:先规划再执行|按计划执行|分步执行)?(?:请|帮我|先|然后|再|最后|并)*\s*/u,
        "",
      );
    if (/草稿|示例|模板|方法|步骤|指南|建议|之前|前先|不要执行|不实际/u.test(direct)) continue;
    if (actions.some((a) => a.verb.test(direct) && !tools.some((t) => a.tool.test(t)))) return true;
  }
  return false;
}
