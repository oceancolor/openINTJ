import { describe, expect, it } from "vitest";
import {
  OFFICE_DOWNGRADE_BANNER,
  coverTitleFromQuery,
  detectOfficeFallbackTool,
  downgradeOfficePathToMarkdown,
  fallbackArtifactPath,
  fallbackCoverSvg,
  officeFallbackPath,
  requestsFileArtifact,
  requestsImageArtifact,
  requestsImageGeneration,
  requestsSlideOrDeck,
  resolveHostArtifactFallback,
  resolveMissingArtifact,
} from "../src/main/artifact-fallback.js";

describe("artifact fallback", () => {
  it("does not materialize files for questions about existing artifacts", () => {
    expect(requestsFileArtifact("海报和讲义都在排队，请写出先打印的一项")).toBe(false);
    expect(requestsFileArtifact("请分析这张图片里的表格")).toBe(false);
    expect(requestsImageGeneration("请比较这两张封面图")).toBe(false);
    expect(requestsFileArtifact("读取原表格并导出一份新的 Excel")).toBe(true);
    expect(requestsImageGeneration("分析文章并生成封面图")).toBe(true);
  });

  it("treats cover-image asks as file artifacts", () => {
    const query = "请生成一张以「大厂病」为主题的评论文章封面图";
    expect(requestsImageArtifact(query)).toBe(true);
    expect(requestsImageGeneration(query)).toBe(true);
    expect(requestsFileArtifact(query)).toBe(true);
    expect(fallbackArtifactPath(query, "task-1")).toBe("artifacts/task-1/cover.svg");
    expect(coverTitleFromQuery(query)).toBe("大厂病");
  });

  it("keeps explicit filenames and markdown fallback for documents", () => {
    expect(fallbackArtifactPath("请生成 report.md 文件", "task-1")).toBe("report.md");
    expect(fallbackArtifactPath("请生成一份项目文档", "task-1")).toBe("artifacts/task-1/result.md");
  });

  it("downgrades explicit Office paths to .md (P0-5)", () => {
    expect(fallbackArtifactPath("请生成 quarterly.docx", "task-1")).toBe("quarterly.md");
    expect(fallbackArtifactPath("写入 deck.pptx", "t")).toBe("deck.md");
    expect(fallbackArtifactPath("保存 data.xlsx", "t")).toBe("data.md");
    expect(downgradeOfficePathToMarkdown("a/b/report.DOCX")).toBe("a/b/report.md");
  });

  it("treats 幻灯片/PPT/表格 as file intents and not image generation", () => {
    const slide = "请做一份带封面的幻灯片";
    expect(requestsSlideOrDeck(slide)).toBe(true);
    expect(requestsFileArtifact(slide)).toBe(true);
    expect(requestsImageGeneration(slide)).toBe(false);
    expect(fallbackArtifactPath(slide, "task-2")).toBe("artifacts/task-2/slides.md");

    const sheet = "生成一份销售表格";
    expect(requestsFileArtifact(sheet)).toBe(true);
    expect(requestsImageGeneration(sheet)).toBe(false);
    expect(fallbackArtifactPath(sheet, "task-3")).toBe("artifacts/task-3/sheet.md");
  });

  it("banners markdown when Office/slide/sheet was requested", () => {
    const artifact = resolveMissingArtifact(
      "请生成季度报告 quarterly.docx",
      "task-1",
      "这是报告正文。",
    );
    expect(artifact.path).toBe("quarterly.md");
    expect(artifact.content.startsWith(OFFICE_DOWNGRADE_BANNER.trim())).toBe(true);
    expect(artifact.content).toContain("这是报告正文。");
  });

  it("materializes a themed SVG when the model omitted write_file", () => {
    const query = "请生成一张以「大厂病」为主题的评论文章封面图";
    const artifact = resolveMissingArtifact(query, "task-9", "先检查 Python 环境。");
    expect(artifact.path).toBe("artifacts/task-9/cover.svg");
    expect(artifact.content).toContain("<svg");
    expect(artifact.content).toContain("大厂病");
    expect(fallbackCoverSvg(query)).toContain("评论文章封面");
  });

  it("reuses an SVG already present in the model answer", () => {
    const artifact = resolveMissingArtifact(
      "生成封面图",
      "t",
      '说明如下\n<svg xmlns="http://www.w3.org/2000/svg"></svg>',
    );
    expect(artifact.content).toBe('<svg xmlns="http://www.w3.org/2000/svg"></svg>');
  });

  it("does not route vision-understanding asks to the image model", () => {
    expect(requestsImageGeneration("请分析这张图片里的表格")).toBe(false);
    expect(requestsImageArtifact("请分析这张图片里的表格")).toBe(true);
  });

  it("does not treat preview/show requests as image generation", () => {
    expect(requestsImageGeneration("预览刚才生图的产物")).toBe(false);
    expect(requestsImageGeneration("在预览区域展示")).toBe(false);
  });

  it("P1: prefers create_docx/pptx/xlsx when tools are registered", () => {
    expect(detectOfficeFallbackTool("请生成季度报告 quarterly.docx")).toBe("create_docx");
    expect(detectOfficeFallbackTool("请做一份带封面的幻灯片")).toBe("create_pptx");
    expect(detectOfficeFallbackTool("生成一份销售表格")).toBe("create_xlsx");
    expect(officeFallbackPath("请生成 quarterly.docx", "t1", "create_docx")).toBe("quarterly.docx");

    const has = (name: string) =>
      name === "create_docx" || name === "create_pptx" || name === "create_xlsx";
    const doc = resolveHostArtifactFallback(
      "请生成季度报告 quarterly.docx",
      "task-1",
      "标题\n\n第一段。",
      has,
    );
    expect(doc.kind).toBe("office");
    if (doc.kind === "office") {
      expect(doc.tool).toBe("create_docx");
      expect(doc.path).toBe("quarterly.docx");
      expect(doc.params["path"]).toBe("quarterly.docx");
      expect(doc.params["body"]).toEqual(["标题", "第一段。"]);
    }

    const slide = resolveHostArtifactFallback(
      "请做一份带封面的幻灯片",
      "task-2",
      "要点A\n要点B",
      has,
    );
    expect(slide.kind).toBe("office");
    if (slide.kind === "office") {
      expect(slide.tool).toBe("create_pptx");
      expect(slide.path).toBe("artifacts/task-2/slides.pptx");
    }
  });

  it("P1: falls back to markdown write_file when Office tools absent", () => {
    const artifact = resolveHostArtifactFallback(
      "请生成季度报告 quarterly.docx",
      "task-1",
      "正文",
      () => false,
    );
    expect(artifact.kind).toBe("write_file");
    if (artifact.kind === "write_file") {
      expect(artifact.path).toBe("quarterly.md");
      expect(artifact.content.startsWith(OFFICE_DOWNGRADE_BANNER.trim())).toBe(true);
    }
  });
});
