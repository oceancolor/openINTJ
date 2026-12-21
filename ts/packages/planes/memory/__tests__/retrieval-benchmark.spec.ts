/**
 * 检索召回质量基准：
 *  1. simple@dim64 始终跑，做回归守护（"别比现在更差"）。
 *  2. 三方对比（simple vs xenova vs ollama）：默认只跑 simple；设 RUN_EMBED_COMPARE=1 时
 *     额外加载 xenova / ollama（需各自 peer dep / 本地服务），打印同一套 cases 的评分表对比。
 *
 * 复用 `benchmarkRetrieval`（可插拔 embedder + 维度自动探测 + 全异步）。
 */
import { SimpleEmbedder, TaskType, cosineSimilarity } from "@openintj/core";
import { describe, expect, it } from "vitest";
import { ContextEngine } from "../src/context-engine.js";
import {
  type BenchmarkResult,
  benchmarkEmbedderCosine,
  benchmarkRetrieval,
  formatBenchmarkRow,
} from "../src/eval/retrieval-benchmark.js";
import { MemoryStore } from "../src/store.js";

const evaluateE5 = async (
  embedder: import("@openintj/embed-xenova").XenovaEmbedder,
  examples: readonly (readonly [string, string])[],
  unrelated: readonly string[],
) => {
  const store = new MemoryStore({}, { embedder });
  for (const [text] of examples) await store.addLongTermAsync(text);
  const fixed = new ContextEngine({ store, minSemanticSimilarity: 0.87 });
  const adaptive = new ContextEngine({ store });
  const measure = async (engine: ContextEngine) => {
    let hits = 0;
    let extra = 0;
    let abstained = 0;
    let falsePositives = 0;
    const recall = async (query: string) => {
      const { memoryFragments } = await engine.build({
        query,
        topK: 6,
        history: [],
        systemPrompt: "",
        taskType: TaskType.ANALYSIS,
      });
      return memoryFragments.map((f) => f.content);
    };
    for (const [text, query] of examples) {
      const selected = await recall(query);
      if (selected.includes(text)) hits++;
      extra += selected.filter((item) => item !== text).length;
    }
    for (const query of unrelated) {
      const selected = await recall(query);
      if (!selected.length) abstained++;
      falsePositives += selected.length;
    }
    return { hits, extra, abstained, falsePositives };
  };
  let rawTop1 = 0;
  for (const [text, query] of examples) {
    const vector = await embedder.embedQuery(query);
    const best = store.all
      .map((f) => ({ text: f.content, score: cosineSimilarity(vector, f.embedding) }))
      .sort((a, b) => b.score - a.score)[0];
    if (best?.text === text) rawTop1++;
  }
  const report = {
    rawTop1,
    queries: examples.length,
    negatives: unrelated.length,
    fixed: await measure(fixed),
    adaptive: await measure(adaptive),
  };
  console.log(report);
  return report;
};

describe("retrieval benchmark (pluggable embedder)", () => {
  // RUN_E5_RECALL=1 uses the real quantized ONNX model, including query/passage
  // prefixes. Compare raw ranking with what the agent actually sees.
  it.runIf(process.env["RUN_E5_RECALL"] === "1")(
    "Chinese paraphrase recall and no-answer control with multilingual-e5-small",
    async () => {
      const { XenovaEmbedder, loadXenovaEmbedderConfigFromEnv } = await import(
        "@openintj/embed-xenova"
      );
      const embedder = new XenovaEmbedder({
        ...loadXenovaEmbedderConfigFromEnv(),
        model: "Xenova/multilingual-e5-small",
      });
      const examples = [
        ["我习惯在出差时坐高铁，二等座靠窗", "出远门我偏向选择哪种交通工具？"],
        ["家庭相册每天凌晨三点做增量备份", "照片什么时候自动存副本？"],
        ["周一上午九点有团队例会", "这周集体开会的时间？"],
        ["本季度市场投放不得超过三万元", "这季广告预算最高多少？"],
        ["对外材料请同时给出中英双语版本", "发给海外客户的介绍应使用哪几种语言？"],
        ["验收环节由林晓签字", "最后谁来确认交付？"],
        ["所有线上变更都要备好回滚脚本", "上线前如何应对部署失败？"],
        ["初稿通过后再预约印刷厂排期", "什么时候可以把手册送去付印？"],
        ["小孩周五傍晚六点要接回家", "星期五几点去学校？"],
        ["出差住宿上限是每晚四百元", "酒店可以报销多少钱一晚？"],
        ["最近咖啡喝太多，下午只喝花草茶", "午饭后我一般会选什么饮料？"],
        ["生产环境只允许用 PostgreSQL 数据库", "正式系统采用哪种关系型存储？"],
      ] as const;
      const unrelated = [
        "电脑风扇声音太大怎么办？",
        "婚礼上应该选哪首钢琴曲？",
        "蓝莓酱怎么做？",
        "写一个二分查找函数",
        "高山徒步需要准备什么装备？",
        "上个月电费多少钱？",
        "办公室空调设置几度？",
        "如何去除棉布上的油渍？",
      ];
      await embedder.embed("warmup");
      const original = await evaluateE5(embedder, examples, unrelated);
      expect(original.rawTop1).toBeGreaterThanOrEqual(11);
      expect(original.adaptive.hits).toBeGreaterThanOrEqual(10);
      expect(original.adaptive.hits).toBeGreaterThan(original.fixed.hits);
      expect(original.adaptive.extra).toBeLessThanOrEqual(1);
      expect(original.adaptive.abstained).toBe(unrelated.length);

      // Separate notes and queries exercise new topics, including misleading
      // overlaps such as 测试版 / 单元测试. Compare against the fixed policy.
      const control = await evaluateE5(
        embedder,
        [
          ["周六早晨我在公园跑五公里", "周末我的晨练项目是什么？"],
          ["给客户的合同由法务先审阅", "签约前应该找哪个部门把关？"],
          ["每月最后一天整理消费记录", "我什么时候做家庭记账？"],
          ["公司访客必须提前一天登记", "外来人员到办公室要预先办什么手续？"],
          ["新功能默认只对内部员工开放", "测试版哪些人有资格使用？"],
          ["午休期间把手机设为静音", "中午休息时如何处理来电提示？"],
          ["租借的书下周二之前要还给图书馆", "借阅到期是星期几？"],
          ["我的演示文稿采用深蓝底色", "做幻灯片时背景用哪种颜色？"],
          ["每次提交代码前都跑一遍单元测试", "推送改动之前怎么检查程序质量？"],
          ["停车发票需要上传到财务系统", "车辆停放的票据交到哪里？"],
        ],
        [
          "怎样做一道番茄炒蛋？",
          "教我给路由器改无线密码",
          "查询最近一班地铁发车时间",
          "今年年假还有几天？",
          "如何把录音导出成 MP3？",
          "为一只新领养的猫取名",
          "适合客厅的绿植有哪些？",
          "天气变冷应该怎样给自行车胎打气？",
        ],
      );
      expect(control.adaptive.hits).toBeGreaterThanOrEqual(control.fixed.hits);
      expect(control.adaptive.extra).toBeLessThanOrEqual(control.fixed.extra);
      expect(control.adaptive.abstained).toBeGreaterThanOrEqual(control.fixed.abstained);
      expect(control.adaptive.falsePositives).toBeLessThanOrEqual(control.fixed.falsePositives);
    },
    180_000,
  );

  it("simple@dim64 达到召回质量基线（MemoryRetriever 路径）", async () => {
    const r = await benchmarkRetrieval(new SimpleEmbedder(64));
    console.log(formatBenchmarkRow(r));
    expect(r.dimension).toBe(64);
    expect(r.summary.ndcg).toBeGreaterThanOrEqual(0.55);
    expect(r.summary.recall).toBeGreaterThanOrEqual(0.55);
    expect(r.summary.mrr).toBeGreaterThanOrEqual(0.6);
  });

  it("simple 纯 cosine 基准：维度不改变质量（词袋哈希无真语义）", async () => {
    const d32 = await benchmarkEmbedderCosine(new SimpleEmbedder(32));
    const d256 = await benchmarkEmbedderCosine(new SimpleEmbedder(256));
    console.log(`[cosine] ${formatBenchmarkRow(d32)}`);
    console.log(`[cosine] ${formatBenchmarkRow(d256)}`);
    // 哈希词袋：维度只影响碰撞概率，不引入语义 → nDCG 基本持平。
    expect(Math.abs(d32.summary.ndcg - d256.summary.ndcg)).toBeLessThan(0.15);
  });

  // 三方对比：默认 skip（避免 CI 下载模型 / 连本地服务）。
  const runCompare = process.env["RUN_EMBED_COMPARE"] === "1";
  it.runIf(runCompare)(
    "三方对比 simple vs xenova vs ollama（RUN_EMBED_COMPARE=1）",
    async () => {
      type Ctor = new () => import("@openintj/core").EmbeddingProvider;
      const embedders: Array<{
        label: string;
        make: () => import("@openintj/core").EmbeddingProvider;
      }> = [{ label: "simple", make: () => new SimpleEmbedder(64) }];

      try {
        const { XenovaEmbedder } = (await import("@openintj/embed-xenova")) as {
          XenovaEmbedder: Ctor;
        };
        embedders.push({ label: "xenova", make: () => new XenovaEmbedder() });
      } catch (e) {
        console.warn(`[retrieval-benchmark] skip xenova: ${(e as Error).message}`);
      }

      try {
        const { OllamaEmbedder } = (await import("@openintj/embed-ollama")) as {
          OllamaEmbedder: Ctor;
        };
        embedders.push({ label: "ollama", make: () => new OllamaEmbedder() });
      } catch (e) {
        console.warn(`[retrieval-benchmark] skip ollama: ${(e as Error).message}`);
      }

      // 两套基准并列：MemoryRetriever 路径（产品实际路径）+ 纯 cosine（隔离 embedder 语义）。
      const memResults: BenchmarkResult[] = [];
      const cosResults: BenchmarkResult[] = [];
      for (const e of embedders) {
        try {
          memResults.push(await benchmarkRetrieval(e.make()));
          cosResults.push(await benchmarkEmbedderCosine(e.make()));
        } catch (err) {
          console.warn(`[retrieval-benchmark] ${e.label} failed: ${(err as Error).message}`);
        }
      }
      console.log("--- MemoryRetriever 路径 ---");
      for (const r of memResults) console.log(formatBenchmarkRow(r));
      console.log("--- 纯 cosine（隔离 embedder 语义）---");
      for (const r of cosResults) console.log(`[cosine] ${formatBenchmarkRow(r)}`);
      // 至少 simple 跑出来了；对比数字进 CI 日志供人工判读。
      expect(memResults.length).toBeGreaterThanOrEqual(1);
    },
    120_000,
  );
});
