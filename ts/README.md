# OpenINTJ — TS Monorepo (v3)

> 代码仓库：<https://github.com/oceancolor/openINTJ>
>
> 这是 OpenINTJ v3 的 TypeScript 重写仓。Python 实现冻结在 tag `v2.0-python-reference`，详见 [../docs/architecture/python-reference.md](../docs/architecture/python-reference.md)。

## 仓库结构

```
ts/
├── packages/
│   ├── core/                    核心：循环 + 钩子 + 类型
│   ├── runtime/                 RFC-011 统一装配面：PromptSection 注册表 + run 前置链
│   ├── profile/                 RFC-014 个人档案：结构化、可编辑的记忆控制面
│   ├── scheduler/               RFC-015 调度器：持久定时任务 + 补跑/安静时段/通知事件
│   ├── connectors/              RFC-016/017 连接器：笔记/日历/邮件（含可写面）+ MCP 客户端
│   ├── channels/                RFC-018 消息/移动通道：调度事件 → webhook 出站通知
│   ├── voice/                   RFC-019 语音输入：STT 提供者（HTTP 兼容端点 / mock）
│   ├── sync/                    RFC-019 跨端同步：档案 + 定时任务 Bundle v1 合并
│   ├── shared/                  跨包工具
│   ├── planes/
│   │   ├── control/             控制平面：GoalParser + Planner DAG
│   │   ├── execution/           执行平面：ToolHub + AgentPool + 线程原语
│   │   ├── memory/              记忆平面：HybridRetriever + ShaderPipeline + 三层记忆
│   │   └── governance/          治理平面：Policy + Audit + Quota
│   ├── llm/
│   │   ├── runtime/             统一 ModelRuntime（provider 选择 / 指纹 / 健康状态）
│   │   ├── ollama/              Ollama 本地适配
│   │   ├── hunyuan/             腾讯混元适配
│   │   └── openai-compat/       OpenAI 兼容占位（尚未接入 runtime）
│   └── storage/
│       ├── lance/               LanceDB 向量库
│       └── sqlite/              SQLite 元数据/审计
├── apps/
│   ├── desktop/                 Electron 客户端
│   ├── cli/                     终端版（开发/调试）
│   └── server/                  可选：HTTP 服务（云端模式）
└── docs/
    ├── rfcs/                    架构设计 RFC
    └── architecture/            架构图、ADR
```

## 快速开始

```bash
# 安装依赖
pnpm install

# 启动 CLI（最小验证）
pnpm cli

# 启动桌面客户端开发模式
pnpm desktop:dev

# 跑测试
pnpm test

# 类型检查
pnpm typecheck

# 格式化 + lint 修复
pnpm lint:fix
```

## INTJ 判断、任务地图与评测

桌面端对规划和分析任务在同一次规划请求中区分目标、事实线索、待验证假设、异议和备选方案。普通问答不逐节点调用模型。对话中的「只给方案，不要执行」用于只看计划，「请先规划再执行，读取 package.json 并归纳包名」可触发逐步执行。启用 `OPENINTJ_TASK_POOL=1` 后，适用的规划和分析任务也会按显性计划调度。生成文件、图片等专用流程仍走原有入口。

- 任务地图复用桌面显示的步骤和依赖。未显式启用 TaskPool 时，按用户指示执行的地图使用本轮内存队列串行运行。启用 TaskPool 且使用真实数据目录时，图和检查点写入 SQLite。
- 只有依赖已验收的节点才能开始。文字节点不下发工具，验收依据来自模型的结构化回执。工具节点还须匹配本次实际调用的工具和成功结果。自然语言验收条件由模型判断，回执不能独立证明结论正确。
- 缺少依赖、验证方式或验收标准的计划不能调度。受阻时跳过依赖该节点的后续工作。关键前提失效时停止旧图，最多生成一次修订建议，不自动重做外部操作。日志中的 `plan.created` 和 `plan.step` 分别记录计划和实际节点结果。

### 独立判断与确定性验证（Product Behavior 1.4.0）

CLI、服务端和桌面端共用判断逻辑。对能完整解析的短问题，直接根据条件计算或推导，返回赞同、反对或无法确定。比如「所有注册的人都付款，小陆付款。我认为小陆注册，你同意吗？」缺少从付款推出注册的规则，结果是无法确定。若用户断言「一定注册」，则反对该确定性断言。观察到相关性也不足以单独证明因果。

- 本地判断覆盖短算式、明确单价和预算、有限排序与选购、部分中文条件推理。十进制算式按精确分数比较，金额按分计算。遇到范围外的语义、外部操作或复合任务，保留原流程。请求表态时，模型会收到固定的独立判断提示。
- 普通答复检查显式算式、同名同单位的数值约束、明确指定的输出字段和直接冲突的立场。发现矛盾时最多调用一次无工具的文本修订。复核仍有矛盾时，该轮标为失败。无法解析时记为未验证，不据此断言正确。
- 桌面任务地图在放行后继节点前检查文字回执。任务和节点均明确要求计算且原始条件含多个数值时，适用范围内的节点须提供一条算式，操作数可追溯到原任务或上游交付，结果须与交付值一致。全部节点结束后单独检查汇总内容。算式成立不保证选对公式，只有能从原条件独立求解的问题才进一步核对参考值。

运行指标中，`intjLocalJudgment` 表示命中本地判断，`intjVerdict_support`、`intjVerdict_reject`、`intjVerdict_uncertain` 记录立场。`intjCheckedClaims` 表示答复核验涉及的断言数，`intjVerificationFailed` 标记最终核验失败。`mapAcceptedSteps` 统计通过节点验收的数量，`mapCheckedSteps` 只统计其中实际做过数值核验的节点。最终交付失败时，即使所有节点已通过，任务完成率仍为零。

使用本地多语模型时，设置 `EMBEDDING_PROVIDER=xenova`、`XENOVA_MODEL=Xenova/multilingual-e5-small`，并为新模型选择独立的 `OPENINTJ_DATA_DIR`。可通过 `XENOVA_CACHE_DIR` 复用已下载的权重。默认门槛按合格候选的原始余弦分差在 0.85 至 0.89 之间变化。显式配置 `ContextEngine.minSemanticSimilarity` 可固定门槛。相关性不足时允许零注入。

在本目录构建后，可离线跑合成样例。命令只输出聚合分数，不调用模型。

```sh
pnpm build
node apps/cli/dist/index.js eval-intj apps/cli/fixtures/intj.synthetic.json
pnpm exec vitest run apps/desktop/__tests__/task-map.spec.ts
```

输入格式见[合成样例](./apps/cli/fixtures/intj.synthetic.json)。用真实样本评测时，每轮填写最终答复和实际完成状态。从同一轮的计划读取 `judgment.assumptions` 和 `steps`，将节点记录按发生顺序映射为 `events`，其中 `stepId` 对应 `id`。由独立标注者填写 `expectedAssumptions`，同一假设的等价表述可合并成一个数组。

| 指标 | 统计口径 |
| --- | --- |
| fillerRatio | 首尾客套语占非空白字符的比例，不能直接换算成 token 费用 |
| assumptionRecall | 识别出的独立标注假设数除以标注数，按规范化文本或别名匹配 |
| planAdherence | 依赖已通过且实际验收成功的节点数除以计划节点数 |
| taskClosure | 按记录完成的任务比例，已调度的地图要求所有节点按依赖通过验收 |

没有相应分母时返回 `null`。主动阻塞和重规划另行计数。要复跑真实 E5 对照，将 `RUN_E5_RECALL` 设为 `1` 后运行 `pnpm exec vitest run packages/planes/memory/__tests__/retrieval-benchmark.spec.ts`，首次运行可能下载权重。

### 桌面端本地模型 A/B

这组对照评估整个代理。1.4.0 可在推理前求解部分题目，答案仍走同一评分器。报告中的 `usage.noCallRows` 单列未调用模型的题数，执行题必须进入任务地图。固定题已用于开发回归，评估泛化时应另留未见题，并单列首次得分。

[固定题本和评分规则](./apps/desktop/__tests__/intj-ab-cases.ts)覆盖 12 道中文题。原版和候选版分别构建，单独加载各自的依赖包。每题使用新会话、内存存储和 simple 嵌入，禁用工具、分类器、输入改写和跨轮学习。仅在显式请求时按节点执行。桌面端的启动模型是带调用断言的替身，实际推理由每轮注入的 llama.cpp 客户端完成。任一模型请求失败、缺失用量或意外调用替身都会中止采集。

在独立目录准备基线（本次为 `4d3f8b1`），在两份源码的 `ts` 目录分别运行 `pnpm install --frozen-lockfile` 和 `pnpm exec turbo run build --filter='@openintj/desktop^...'`。本地启动同一台 llama.cpp 服务，例如在另一终端运行以下命令。两轮间保持权重、量化、推理程序和参数不变。

```sh
llama-server -m qwen2.5-1.5b-instruct-q4_k_m.gguf --alias openintj-qwen25-1.5b --host 127.0.0.1 --port 18937 -c 8192 -np 1 --offline --no-webui --no-cache-prompt
```

从候选版的 `ts` 目录启动 PowerShell。将基线路径改为已构建的副本。仅复制题本和采集脚本，评分留到两组完成后执行。每次使用同一新目录保存两份输出，因为工作区绝对路径也会进入系统提示。

```powershell
$baseline = (Resolve-Path '../path-to-baseline/ts').Path
$candidate = (Get-Location).Path
$out = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$tests = 'apps/desktop/__tests__'
Copy-Item -LiteralPath "$tests/intj-ab-cases.ts","$tests/intj-ab.live.spec.ts" -Destination "$baseline/$tests"
$env:INTJ_AB_MODEL = 'openintj-qwen25-1.5b'
$env:RUN_INTJ_AB = '1'
try {
  foreach ($side in @('baseline','candidate')) {
    if ($side -eq 'baseline') {
      Set-Location -LiteralPath $baseline
      $env:INTJ_AB_EXPECT_VERSION = '1.3.0'
    } else {
      Set-Location -LiteralPath $candidate
      $env:INTJ_AB_EXPECT_VERSION = '1.4.0'
    }
    $env:INTJ_AB_OUTPUT = Join-Path $out "$side.json"
    pnpm exec vitest run "$tests/intj-ab.live.spec.ts"
    if ($LASTEXITCODE) { throw "采集失败 $side" }
  }
  $env:INTJ_AB_COMPARE_DIR = $out
  pnpm exec vitest run "$tests/intj-ab-compare.spec.ts"
  if ($LASTEXITCODE) { throw '评分失败' }
  Get-Content -LiteralPath "$out/report.json" -Encoding utf8
} finally {
  Set-Location -LiteralPath $candidate
  $env:RUN_INTJ_AB = $env:INTJ_AB_COMPARE_DIR = $null
}
```

采集脚本只连接本机回环地址，可用 `INTJ_AB_PORT` 修改端口。温度为 0，种子为 42，每次最多生成 1024 个 token，保留各阶段更低的上限。报告统计所有模型调用返回的输入和输出用量，包括规划、节点执行和修订。题目通过要求运行完成且最终答复符合预设判据。错误附和、立场不明和正向对照分别统计。节点偏差为未按依赖通过验收的节点占比，没有调度观测时为 `null`。文本回执通过不能证明答案正确。小样本分数仅用于发现回归，不能外推为其他模型或真实个人任务的成功率。

## 工程要求

- Node ≥ 20.10
- pnpm ≥ 9.0
- 强类型：`strict: true` + `noUncheckedIndexedAccess` + `exactOptionalPropertyTypes`
- 强 lint：Biome 默认配置 + 手工增强（详见 [biome.json](./biome.json)）
- 强测试：每个 package 必须有 Vitest 单测；plane 级别需要"行为对齐测试"

## 路线图

当前实现与设计边界见 [docs/architecture/next-session.md](../docs/architecture/next-session.md) 和
[docs/rfcs/](../docs/rfcs/)：

1. [RFC-001 TAO + ReAct 双层循环](../docs/rfcs/RFC-001-tao-react-loop.md)
2. [RFC-002 函数钩子系统](../docs/rfcs/RFC-002-hooks-system.md)
3. [RFC-003 多线程 / 任务池 / 钝化记忆三方向](../docs/rfcs/RFC-003-three-architecture-directions.md)
4. [RFC-004 桌面客户端 IPC 协议](../docs/rfcs/RFC-004-desktop-ipc-protocol.md)
5. [RFC-005 本地模型运行时](../docs/rfcs/RFC-005-local-model-runtime.md)
6. [RFC-006 产品行为契约](../docs/rfcs/RFC-006-product-behavior-contract.md)
7. [RFC-007 TaskPool 编排](../docs/rfcs/RFC-007-task-orchestration.md)
8. [RFC-008 输入结构化与消歧](../docs/rfcs/RFC-008-structured-input-and-disambiguation.md)
9. [RFC-009 Session Journal](../docs/rfcs/RFC-009-session-journal.md)
10. [RFC-010 斜杠命令与 Agent Handle](../docs/rfcs/RFC-010-agent-handle-and-commands.md)
11. [RFC-011 统一 Runtime 与提示词段](../docs/rfcs/RFC-011-unified-runtime-and-prompt-sections.md)
12. [RFC-012 压缩 / 能力缝 / Subagent](../docs/rfcs/RFC-012-compaction-seams-and-subagents.md)（§1 压缩+检查点、§3 Subagent 已落地；§2 Fs/Shell 缝仍 Deferred）
13. [RFC-013 交互审批与能力授权](../docs/rfcs/RFC-013-interactive-approval-and-grants.md)
14. [RFC-014 个人档案](../docs/rfcs/RFC-014-personal-profile.md)
15. [RFC-015 Scheduler 与通知](../docs/rfcs/RFC-015-scheduler-and-notifications.md)
16. [RFC-016 连接器框架与 MCP](../docs/rfcs/RFC-016-connector-framework-and-mcp.md)
17. [RFC-017 可写连接器](../docs/rfcs/RFC-017-writable-connectors.md)
18. [RFC-018 消息/移动通道](../docs/rfcs/RFC-018-channels.md)
19. [RFC-019 语音输入与跨端同步](../docs/rfcs/RFC-019-voice-and-sync.md)

> RFC-005–RFC-019 的核心实现已落地（RFC-012 §2 与各 RFC 明示的 Deferred 项除外）。
> 生产收口项与真实环境验收不在本 README 重复维护，统一以 `next-session.md` 文首工作队列为准。
