/**
 * Electron Main Process 入口（OpenINTJ Desktop v0.3）
 *
 * - createMainWindow()：BrowserWindow + preload bridge
 * - assembleDesktopAgent()：装配 4-plane + TAO/ReAct
 * - registerIpcHandlers()：按 RFC-004 注册 IPC 通道
 * - 应用生命周期 + 窗口管理
 */

import { spawn } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createConnectorsFromMcpConfigs } from "@openintj/connectors";
import { probeOllama } from "@openintj/model-runtime";
import { loadOpenintjEnv, summarizeLlmEnv } from "@openintj/shared";
import {
  BrowserWindow,
  Menu,
  app,
  dialog,
  nativeTheme,
  safeStorage,
  session,
  shell,
} from "electron";
import { CHROME_BG, CHROME_PANEL, CHROME_SYMBOL } from "../shared/chrome.js";
import {
  type AppConfig,
  DEFAULT_DESKTOP_MODEL_PROFILE_ID,
  MODEL_DEFAULTS_VERSION,
  type ModelProvider,
  type OllamaCheckResponse,
  SEARCH_CREDENTIAL_ID,
  TITLE_BAR_HEIGHT,
} from "../shared/ipc-protocol.js";
import { type DesktopAgent, assembleDesktopAgent } from "./agent.js";
import { type ConfigService, createConfigService } from "./config-store.js";
import { type CredentialStore, createCredentialStore } from "./credential-store.js";
import { type IpcDeps, type IpcRegistration, registerIpcHandlers } from "./ipc-handlers.js";
import { createModelRegistry } from "./model-registry.js";
import {
  keepDevWindowOnRestart,
  resolveRendererLoad,
  shouldFallbackToRendererFile,
} from "./renderer-boot.js";
import { type AutoUpdaterHandle, initAutoUpdater } from "./updater.js";
import { type WorkbenchStore, createWorkbenchStore } from "./workbench-store.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// 1) 优先从仓库根 .env.local / .env 注入 env（不覆盖已存在键，PowerShell $env: 仍最优先）。
//    打包后 .env 不在 asar 里，靠用户 OS 级 env 注入；这里 silent 失败即可。
loadOpenintjEnv({ logPrefix: "[OpenINTJ desktop env]" });

// 2) 关掉 Chromium 后台探测的网络噪音（国内 GFW 经常让这些请求报 SSL 握手错）。
//    这些组件即使打开也不参与 OpenINTJ 业务，关闭安全无副作用。
//    必须在 app.whenReady() 前调用。
if (process.env["OPENINTJ_DESKTOP_KEEP_BG_NET"] !== "1") {
  app.commandLine.appendSwitch("disable-background-networking");
  app.commandLine.appendSwitch("disable-component-update");
  app.commandLine.appendSwitch("disable-domain-reliability");
  app.commandLine.appendSwitch(
    "disable-features",
    [
      "SafeBrowsing",
      "NetworkTimeServiceQuerying",
      "DialMediaRouteProvider",
      "MediaRouter",
      "OptimizationHints",
      "Translate",
      "InterestFeedContentSuggestions",
    ].join(","),
  );
}

let mainWindow: BrowserWindow | undefined;
let agent: DesktopAgent | undefined;
let updater: AutoUpdaterHandle | undefined;
let config: ConfigService | undefined;
let ipcRegistration: IpcRegistration | undefined;
let agentClosePromise: Promise<void> | undefined;
let workbench: WorkbenchStore | undefined;
let workbenchClosed = false;

const closeAgent = (): Promise<void> => {
  if (!agent) return Promise.resolve();
  agentClosePromise ??= agent.close();
  return agentClosePromise;
};

const closeApplicationState = async (): Promise<void> => {
  await closeAgent();
  if (workbench && !workbenchClosed) {
    workbench.close();
    workbenchClosed = true;
  }
};

const applySavedLlmEnv = (savedConfig: AppConfig): void => {
  if (savedConfig.ollamaBaseUrl) process.env["OLLAMA_BASE_URL"] = savedConfig.ollamaBaseUrl;
  if (savedConfig.ollamaModel) process.env["OLLAMA_MODEL"] = savedConfig.ollamaModel;
  if (savedConfig.ollamaEmbedModel)
    process.env["OLLAMA_EMBED_MODEL"] = savedConfig.ollamaEmbedModel;
  if (
    savedConfig.embedProvider &&
    !process.env["EMBEDDING_PROVIDER"] &&
    !process.env["EMBED_PROVIDER"]
  ) {
    process.env["EMBED_PROVIDER"] = savedConfig.embedProvider;
  }
};

/** 把设置页里的搜索 provider / CredentialStore Key 投影到 env，供 resolveWebSearchConfig 消费。 */
const applySavedSearchEnv = (
  savedConfig: AppConfig,
  credentials?: { get(id: string): string | undefined },
): void => {
  if (savedConfig.searchProvider) {
    process.env["OPENINTJ_SEARCH_PROVIDER"] = savedConfig.searchProvider;
  }
  const key = credentials?.get(SEARCH_CREDENTIAL_ID)?.trim();
  if (key) process.env["OPENINTJ_SEARCH_API_KEY"] = key;
};

/**
 * Ollama 显式生命周期：自检 = 探测 /api/tags 并核对 embedding 模型；
 * 启动 = 找到本机 ollama 可执行文件拉起 `serve`，轮询复检至就绪或超时。
 * 找不到/拉不起不抛错，把原因回给渲染层让用户决定降级。
 */
const resolveOllamaTarget = (): { endpoint: string; embedModel: string } => ({
  endpoint:
    process.env["OLLAMA_EMBED_ENDPOINT"] ??
    process.env["OLLAMA_ENDPOINT"] ??
    process.env["OLLAMA_BASE_URL"] ??
    "http://127.0.0.1:11434",
  embedModel: process.env["OLLAMA_EMBED_MODEL"] ?? "nomic-embed-text",
});

const checkOllamaNow = async (): Promise<OllamaCheckResponse> => {
  const { endpoint, embedModel } = resolveOllamaTarget();
  const probe = await probeOllama(endpoint, 3000, embedModel);
  return {
    endpoint,
    embedModel,
    running: probe.ok,
    modelInstalled: probe.ok,
    ...(probe.models ? { models: probe.models } : {}),
    ...(probe.ok ? {} : { reason: probe.reason ?? "unreachable" }),
  };
};

const findOllamaExecutable = (): string | undefined => {
  const candidates = [
    process.env["OLLAMA_PATH"],
    process.platform === "win32"
      ? path.join(process.env["LOCALAPPDATA"] ?? "", "Programs", "Ollama", "ollama.exe")
      : undefined,
    process.platform === "win32" ? "C:\\Program Files\\Ollama\\ollama.exe" : undefined,
    "/usr/local/bin/ollama",
    "/opt/homebrew/bin/ollama",
  ].filter((item): item is string => Boolean(item));
  return candidates.find((candidate) => existsSync(candidate));
};

const launchOllamaNow = async (): Promise<OllamaCheckResponse> => {
  const before = await checkOllamaNow();
  if (before.running) return before;
  const exe = findOllamaExecutable();
  if (!exe) {
    return {
      ...before,
      launchError: "未找到 ollama 可执行文件（请先安装 Ollama，或手动启动后点重新自检）。",
    };
  }
  try {
    const child = spawn(exe, ["serve"], {
      detached: true,
      windowsHide: true,
      stdio: "ignore",
    });
    child.unref();
  } catch (error) {
    return {
      ...before,
      launchError: `启动 Ollama 失败：${error instanceof Error ? error.message : String(error)}`,
    };
  }
  // 轮询复检：服务通常数秒内就绪，上限 25 秒。
  for (let i = 0; i < 25; i++) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    const probe = await checkOllamaNow();
    if (probe.running) return { ...probe, launched: true };
  }
  return {
    ...(await checkOllamaNow()),
    launched: true,
    launchError: "已尝试启动 Ollama，但 25 秒内服务未就绪（可能仍在加载，或端口被占用）。",
  };
};

const resolveDesktopPaths = (savedConfig: AppConfig): { dataDir: string; workspaceDir: string } => {
  const dataDir =
    process.env["OPENINTJ_DATA_DIR"] ?? path.join(app.getPath("userData"), "memory-store");
  mkdirSync(dataDir, { recursive: true });
  const workspaceDir =
    process.env["OPENINTJ_WORKSPACE_DIR"] ??
    savedConfig.workspaceDir ??
    path.join(app.getPath("documents"), "OpenINTJ");
  mkdirSync(workspaceDir, { recursive: true });
  return { dataDir, workspaceDir };
};

const isOllamaEmbedUnavailable = (error: unknown): boolean => {
  if (!error || typeof error !== "object") return false;
  const code = "code" in error ? String((error as { code?: unknown }).code ?? "") : "";
  const provider =
    "provider" in error ? String((error as { provider?: unknown }).provider ?? "") : "";
  const message = error instanceof Error ? error.message : String(error);
  return (
    provider === "ollama" &&
    (code === "MODEL_PROVIDER_UNAVAILABLE" ||
      code === "MODEL_NOT_INSTALLED" ||
      /Embed provider 'ollama'/i.test(message))
  );
};

const isEmbeddingFingerprintBlock = (error: unknown): boolean => {
  const code =
    error && typeof error === "object" && "code" in error
      ? String((error as { code?: unknown }).code ?? "")
      : "";
  const message = error instanceof Error ? error.message : String(error);
  return (
    code === "EMBEDDING_FINGERPRINT_MISSING" ||
    code === "EMBEDDING_FINGERPRINT_MISMATCH" ||
    /EMBEDDING_FINGERPRINT_/i.test(message)
  );
};

const isLlmCredentialMissing = (error: unknown): boolean => {
  if (!error || typeof error !== "object") return false;
  const code = "code" in error ? String((error as { code?: unknown }).code ?? "") : "";
  const message = error instanceof Error ? error.message : String(error);
  return (
    code === "MODEL_CREDENTIAL_MISSING" ||
    code === "CONFIG_MISSING" ||
    /需要\s+[A-Z0-9_]*API_KEY|missing.*api.?key/i.test(message)
  );
};

const assembleFromSavedConfig = async (
  savedConfig: AppConfig,
  extras: {
    persistMemory?: boolean;
    credentials?: CredentialStore;
    llmProviderOverride?: ModelProvider;
  } = {},
): Promise<DesktopAgent> => {
  applySavedLlmEnv(savedConfig);
  applySavedSearchEnv(savedConfig, extras.credentials);
  const { dataDir, workspaceDir } = resolveDesktopPaths(savedConfig);
  const llmProvider =
    extras.llmProviderOverride ??
    (process.env["LLM_PROVIDER"] as ModelProvider | undefined) ??
    savedConfig.llmProvider ??
    "hunyuan";
  const embedProvider =
    ((process.env["EMBEDDING_PROVIDER"] ?? process.env["EMBED_PROVIDER"]) as
      | "auto"
      | "ollama"
      | "mock"
      | undefined) ?? savedConfig.embedProvider;
  return assembleDesktopAgent({
    llmProvider,
    ...(embedProvider ? { embedProvider } : {}),
    dataDir,
    workspaceDir,
    ...(extras.persistMemory ? { persistenceMode: "memory" } : {}),
    ...(savedConfig.retrievalMode ? { retrievalMode: savedConfig.retrievalMode } : {}),
    ...(savedConfig.enableCommands !== undefined
      ? { enableCommands: savedConfig.enableCommands }
      : {}),
    ...(savedConfig.allowedCommands ? { allowedCommands: savedConfig.allowedCommands } : {}),
    ...(savedConfig.enableDormant !== undefined
      ? { enableDormant: savedConfig.enableDormant }
      : {}),
    ...(savedConfig.enablePersona !== undefined
      ? { enablePersona: savedConfig.enablePersona }
      : {}),
    ...(savedConfig.enableProductBehavior !== undefined
      ? { enableProductBehavior: savedConfig.enableProductBehavior }
      : {}),
    ...(savedConfig.enableSkills !== undefined ? { enableSkills: savedConfig.enableSkills } : {}),
    ...(savedConfig.enableSkillLearning !== undefined
      ? { enableSkillLearning: savedConfig.enableSkillLearning }
      : {}),
    ...(savedConfig.enableClassifier !== undefined
      ? { enableClassifier: savedConfig.enableClassifier }
      : {}),
    ...(savedConfig.enableTaskPool !== undefined
      ? { enableTaskPool: savedConfig.enableTaskPool }
      : {}),
    ...(savedConfig.enableVideoGeneration !== undefined
      ? { enableVideoGeneration: savedConfig.enableVideoGeneration }
      : {}),
    ...(savedConfig.enable3DGeneration !== undefined
      ? { enable3DGeneration: savedConfig.enable3DGeneration }
      : {}),
    ...(savedConfig.videoAspectRatio ? { videoAspectRatio: savedConfig.videoAspectRatio } : {}),
    ...(savedConfig.mcpServers && savedConfig.mcpServers.length > 0
      ? { connectors: createConnectorsFromMcpConfigs(savedConfig.mcpServers) }
      : {}),
    // RFC-013: desktop is the host that can actually ask a human — write/execute
    // tool calls require approval (or a capability grant) unless opted out.
    ...(process.env["OPENINTJ_APPROVAL"] === "0"
      ? {}
      : { approvalRisks: ["write", "execute"] as ("write" | "execute")[] }),
  });
};

/** 本机 Ollama 未开或首次启动未配 LLM Key 时不要让窗口起不来。不改磁盘配置；指纹冲突则本轮改内存库。 */
const assembleFromSavedConfigWithFallback = async (
  savedConfig: AppConfig,
  credentials?: CredentialStore,
  llmProviderOverride?: ModelProvider,
): Promise<DesktopAgent> => {
  const withAutoEmbed = (persistMemory: boolean): Promise<DesktopAgent> => {
    delete process.env["EMBED_PROVIDER"];
    delete process.env["EMBEDDING_PROVIDER"];
    return assembleFromSavedConfig(
      { ...savedConfig, embedProvider: "auto" },
      {
        ...(persistMemory ? { persistMemory: true } : {}),
        ...(credentials ? { credentials } : {}),
        ...(llmProviderOverride ? { llmProviderOverride } : {}),
      },
    );
  };
  try {
    return await assembleFromSavedConfig(savedConfig, {
      ...(credentials ? { credentials } : {}),
      ...(llmProviderOverride ? { llmProviderOverride } : {}),
    });
  } catch (error) {
    if (llmProviderOverride !== "mock" && isLlmCredentialMissing(error)) {
      console.warn(
        "[OpenINTJ desktop] LLM API key missing; launching in mock fallback so you can configure credentials in Settings.",
      );
      return assembleFromSavedConfigWithFallback(savedConfig, credentials, "mock");
    }
    if (isOllamaEmbedUnavailable(error)) {
      console.warn(
        "[OpenINTJ desktop] Ollama embedding unavailable; falling back to auto/simple. Start Ollama or switch Embed in Settings.",
      );
      try {
        return await withAutoEmbed(false);
      } catch (inner) {
        if (!isEmbeddingFingerprintBlock(inner)) throw inner;
        console.warn(
          "[OpenINTJ desktop] disk memory store fingerprint blocks simple embed; opening with in-memory store.",
        );
        return withAutoEmbed(true);
      }
    }
    if (isEmbeddingFingerprintBlock(error)) {
      console.warn(
        "[OpenINTJ desktop] embedding fingerprint blocked persistence; opening with in-memory store.",
      );
      return withAutoEmbed(true);
    }
    throw error;
  }
};

const rendererFile = (): string => path.join(__dirname, "../renderer/index.html");

const loadRenderer = (win: BrowserWindow): void => {
  const target = resolveRendererLoad({
    rendererUrl: process.env["ELECTRON_RENDERER_URL"],
    rendererFile: rendererFile(),
  });
  if (target.kind === "url") {
    console.log(`[OpenINTJ desktop] loading renderer ${target.url}`);
    void win.loadURL(target.url);
    return;
  }
  console.log(`[OpenINTJ desktop] loading renderer file ${target.file}`);
  void win.loadFile(target.file);
};

const createWindow = (): BrowserWindow => {
  const iconPath = path.join(__dirname, "../../resources/icon.png");
  const win = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    title: `OpenINTJ v${app.getVersion()}`,
    backgroundColor: CHROME_BG,
    show: false,
    ...(process.platform === "darwin"
      ? { titleBarStyle: "hiddenInset" as const }
      : process.platform === "win32"
        ? {
            titleBarStyle: "hidden" as const,
            titleBarOverlay: {
              // 与左侧自绘顶栏一体：同底色（bg-panel）、同符号色（菜单文字 muted）。
              color: CHROME_PANEL,
              symbolColor: CHROME_SYMBOL,
              height: TITLE_BAR_HEIGHT,
            },
          }
        : { titleBarStyle: "hidden" as const }),
    ...(existsSync(iconPath) ? { icon: iconPath } : {}),
    webPreferences: {
      contextIsolation: true,
      sandbox: false,
      // electron-vite 把 preload 产物固定打到 index.mjs（ESM）；
      // Electron 28+ 原生支持 .mjs preload，dev/prod 路径一致。
      preload: path.join(__dirname, "../preload/index.mjs"),
    },
  });

  win.once("ready-to-show", () => win.show());
  // 聊天/预览里的 http(s) 链接走系统浏览器（腾讯文档等），不在 Electron 内嵌导航。
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) {
      void shell.openExternal(url);
    }
    return { action: "deny" };
  });
  win.webContents.on(
    "did-fail-load",
    (_event, errorCode, errorDescription, validatedURL, isMainFrame) => {
      console.error(
        `[OpenINTJ desktop] renderer failed to load (${errorCode}): ${errorDescription} url=${validatedURL}`,
      );
      if (
        shouldFallbackToRendererFile({
          isMainFrame,
          errorCode,
          failedUrl: validatedURL,
        }) &&
        existsSync(rendererFile())
      ) {
        console.warn("[OpenINTJ desktop] falling back to built renderer/index.html");
        void win.loadFile(rendererFile());
      }
    },
  );

  return win;
};

/**
 * RFC-019 microphone access for voice input: grant `media` only to the main
 * window's own renderer; every other permission (and any embedded IDE view)
 * is denied. Installing a handler replaces Electron's defaults, so the
 * deny-everything-else branch is explicit.
 */
const installPermissionPolicy = (): void => {
  const isOwnWindow = (webContents: Electron.WebContents | null): boolean =>
    webContents !== null && mainWindow !== undefined && webContents === mainWindow.webContents;
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    callback(isOwnWindow(webContents) && permission === "media");
  });
  session.defaultSession.setPermissionCheckHandler(
    (webContents, permission) => isOwnWindow(webContents) && permission === "media",
  );
};

void app
  .whenReady()
  .then(async () => {
    installPermissionPolicy();
    nativeTheme.themeSource = "light";
    // 持久化的应用配置（用户在 UI 里改的偏好）。优先级：显式 env > 已存配置 > 默认。
    config = createConfigService(path.join(app.getPath("userData"), "config.json"));
    const credentials = createCredentialStore(
      path.join(app.getPath("userData"), "model-credentials.json"),
      safeStorage,
    );
    const modelRegistry = createModelRegistry({ config, credentials });
    let savedConfig = config.get();
    const needsDefaultBump = savedConfig.modelDefaultsVersion !== MODEL_DEFAULTS_VERSION;
    if (needsDefaultBump) {
      savedConfig = config.update({
        activeModelProfileId: DEFAULT_DESKTOP_MODEL_PROFILE_ID,
        llmProvider: "hunyuan",
        modelDefaultsVersion: MODEL_DEFAULTS_VERSION,
        // 已下线的旧混元配置档若曾被持久化，一并移除（凭据走新 id 回退链读取）。
        ...(savedConfig.modelProfiles
          ? {
              modelProfiles: savedConfig.modelProfiles.filter(
                (p) => p.id !== "hunyuan-hy3" && p.id !== "hunyuan-hy4-preview",
              ),
            }
          : {}),
      });
    }
    if (!process.env["HUNYUAN_API_KEY"]) {
      try {
        const storedKey =
          credentials.get(DEFAULT_DESKTOP_MODEL_PROFILE_ID) ??
          credentials.get("hunyuan-hy4-preview") ??
          credentials.get("hunyuan-hy3");
        if (storedKey) process.env["HUNYUAN_API_KEY"] = storedKey;
      } catch (error) {
        console.warn("[OpenINTJ desktop] 无法读取安全存储中的混元凭据", error);
      }
    }

    const { dataDir, workspaceDir } = resolveDesktopPaths(savedConfig);
    workbench = createWorkbenchStore({
      dbPath:
        process.env["OPENINTJ_DESKTOP_NO_PERSIST"] === "1"
          ? ":memory:"
          : path.join(app.getPath("userData"), "workbench.sqlite"),
      defaultWorkspaceRoot: workspaceDir,
      ...(process.env["OPENINTJ_DESKTOP_NO_PERSIST"] === "1" ? {} : { defaultDataDir: dataDir }),
    });
    if (needsDefaultBump) {
      for (const conversation of workbench.bootstrap().conversations) {
        if (
          conversation.modelProfileId === "hunyuan-hy3" ||
          conversation.modelProfileId === "hunyuan-hy4-preview"
        ) {
          workbench.updateConversation(conversation.id, {
            modelProfileId: DEFAULT_DESKTOP_MODEL_PROFILE_ID,
          });
        }
      }
    }
    // 工作区联动：任务会话栏当前打开的工作区是事实源——agent 的文件
    // 工作区根（文件树/工具沙箱）与之对齐，不再各走各的默认值。
    // env 显式指定 OPENINTJ_WORKSPACE_DIR 时以 env 为准。
    if (!process.env["OPENINTJ_WORKSPACE_DIR"]) {
      const openWorkspace = workbench.bootstrap().workspaces[0];
      if (
        openWorkspace &&
        path.resolve(openWorkspace.rootPath) !==
          path.resolve(resolveDesktopPaths(savedConfig).workspaceDir)
      ) {
        savedConfig = config.update({ workspaceDir: openWorkspace.rootPath });
        console.log(`[OpenINTJ desktop] workspace synced to workbench: ${openWorkspace.rootPath}`);
      }
    }
    const llmProvider =
      (process.env["LLM_PROVIDER"] as ModelProvider | undefined) ??
      savedConfig.llmProvider ??
      "hunyuan";
    if (
      process.env["HUNYUAN_MODEL"] === "hy4-preview" ||
      process.env["HUNYUAN_MODEL"] === "hy3" ||
      process.env["HUNYUAN_MODEL"] === "hy3-preview" ||
      process.env["HUNYUAN_MODEL"] === "hunyuan-turbos-latest"
    ) {
      console.warn(
        `[OpenINTJ desktop] 已将旧 Hunyuan 模型 '${process.env["HUNYUAN_MODEL"]}' 迁移为 'hy4'`,
      );
      process.env["HUNYUAN_MODEL"] = "hy4";
    }
    const envSummary = summarizeLlmEnv();
    console.log(`[OpenINTJ desktop] llm: ${envSummary.summary}`);
    if (llmProvider === "hunyuan" && !envSummary.hunyuan.hasKey) {
      console.warn(
        "[OpenINTJ desktop] LLM_PROVIDER=hunyuan 但未读到 HUNYUAN_API_KEY —— strict 模式将报错。\n" +
          "                  把 HUNYUAN_API_KEY 写进仓库根 .env / .env.local，或用 LLM_PROVIDER=auto。",
      );
    }

    agent = await assembleFromSavedConfigWithFallback(savedConfig, credentials);
    console.log(
      `[OpenINTJ desktop] persistence=${agent.persistenceInfo.mode} dataDir=${agent.persistenceInfo.dataDir ?? "<in-memory>"}`,
    );
    // Ollama 自检结果显式打进日志与状态：降级时渲染层会弹提示让用户决定。
    void checkOllamaNow().then((check) => {
      const embed = agent?.status().embed;
      console.log(
        `[OpenINTJ desktop] ollama check: running=${check.running} model=${check.embedModel}` +
          `${check.reason ? ` reason=${check.reason}` : ""} embed=${embed?.provider}/${embed?.model} mode=${embed?.mode}`,
      );
    });
    mainWindow = createWindow();

    // 弹系统目录选择框，选定后即时持久化并热重装 agent。
    const pickDirectory = async (): Promise<string | null> => {
      const res = await dialog.showOpenDialog(mainWindow!, {
        properties: ["openDirectory", "createDirectory"],
        title: "选择 OpenINTJ 工作区目录",
      });
      if (res.canceled || res.filePaths.length === 0) return null;
      const picked = res.filePaths[0]!;
      config?.update({ workspaceDir: picked });
      return picked;
    };
    const reloadAgent = async (): Promise<void> => {
      if (!config) throw new Error("config_unavailable");
      ipcRegistration?.unregister();
      const previous = agent;
      agent = undefined;
      agentClosePromise = undefined;
      if (previous) {
        try {
          await previous.close();
        } catch (error) {
          console.warn("[OpenINTJ desktop] previous agent close failed during reload", error);
        }
      }
      let next: DesktopAgent;
      try {
        next = await assembleFromSavedConfigWithFallback(config.get(), credentials);
      } catch (error) {
        // 重装失败绝不能把全应用 IPC 留在注销状态（曾导致选目录、
        // 状态、聊天全部无反应）：用旧 agent 重新注册，错误向上抛，
        // 调用方（配置更新/选目录）会把失败如实回报给界面。
        console.error("[OpenINTJ desktop] agent reload failed; restoring previous agent", error);
        agent = previous;
        if (previous && mainWindow && !mainWindow.isDestroyed()) {
          ipcRegistration = registerIpcHandlers(
            previous,
            mainWindow.webContents,
            undefined,
            ipcDeps,
          );
          try {
            previous.scheduler.start();
          } catch {
            // 调度器恢复失败不影响 IPC 可用性。
          }
        }
        throw error;
      }
      agent = next;
      if (mainWindow && !mainWindow.isDestroyed()) {
        ipcRegistration = registerIpcHandlers(agent, mainWindow.webContents, undefined, ipcDeps);
        // RFC-015: restart the scheduler for the fresh agent (old one stopped in close()).
        agent.scheduler.start();
        // RFC-016: initialize async connectors (MCP) for the fresh agent.
        void agent.initConnectors();
      }
      console.log(
        `[OpenINTJ desktop] agent reloaded persistence=${agent.persistenceInfo.mode} dataDir=${agent.persistenceInfo.dataDir ?? "<in-memory>"}`,
      );
    };
    const restart = async (): Promise<void> => {
      if (
        keepDevWindowOnRestart({
          isPackaged: app.isPackaged,
          rendererUrl: process.env["ELECTRON_RENDERER_URL"],
        })
      ) {
        // electron-vite 把 Vite URL 注进当前进程。relaunch 会丢掉开发服务器，窗口变白屏。
        await reloadAgent();
        if (mainWindow && !mainWindow.isDestroyed()) {
          mainWindow.webContents.reloadIgnoringCache();
        }
        return;
      }
      ipcRegistration?.unregister();
      await closeApplicationState();
      app.relaunch();
      app.quit();
    };
    // Windows/Linux：系统标题栏与菜单合成 renderer 一行；macOS 菜单仍在系统栏。
    if (process.platform === "darwin") {
      Menu.setApplicationMenu(
        Menu.buildFromTemplate([
          { role: "appMenu" },
          {
            label: "File",
            submenu: [
              {
                label: "重启",
                click: () => {
                  void restart();
                },
              },
              { type: "separator" },
              { role: "quit", label: "退出" },
            ],
          },
          { role: "editMenu" },
          { role: "viewMenu" },
          { role: "windowMenu" },
        ]),
      );
    } else {
      Menu.setApplicationMenu(null);
    }
    const ipcDeps: IpcDeps = {
      pickDirectory,
      restart,
      reloadAgent,
      checkOllama: checkOllamaNow,
      launchOllama: launchOllamaNow,
      credentials,
      modelRegistry,
      workbench,
      credentialEnv: {
        hunyuan: Boolean(process.env["HUNYUAN_API_KEY"]),
        kimi: Boolean(process.env["KIMI_API_KEY"] ?? process.env["MOONSHOT_API_KEY"]),
        minimax: Boolean(process.env["MINIMAX_API_KEY"]),
        glm: Boolean(process.env["GLM_API_KEY"] ?? process.env["ZAI_API_KEY"]),
      },
      ...(config ? { config } : {}),
    };
    ipcRegistration = registerIpcHandlers(agent, mainWindow.webContents, undefined, ipcDeps);
    // RFC-015: start the scheduler (catch-up pass fires anything missed offline).
    agent.scheduler.start();
    // RFC-016: initialize async connectors (MCP) in the background.
    void agent.initConnectors();
    loadRenderer(mainWindow);

    // #6 自动更新：仅打包后真正生效；dev/测试为 no-op。
    updater = initAutoUpdater({ getWebContents: () => mainWindow?.webContents });

    app.on("activate", () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        mainWindow = createWindow();
        if (agent) {
          ipcRegistration?.unregister();
          ipcRegistration = registerIpcHandlers(agent, mainWindow.webContents, undefined, ipcDeps);
        }
        loadRenderer(mainWindow);
      }
    });
  })
  .catch((error: unknown) => {
    const message = error instanceof Error ? error.message : String(error);
    console.error("[OpenINTJ desktop] startup failed:", error);
    // Modal dialogs block forever under headless xvfb / Playwright (no operator).
    const headless =
      process.env["CI"] === "true" ||
      process.env["OPENINTJ_PLAYWRIGHT"] === "1" ||
      process.env["OPENINTJ_E2E_APPROVAL_SMOKE"] === "1";
    if (!headless) {
      dialog.showErrorBox("OpenINTJ 启动失败", message);
    }
    app.exit(1);
  });

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});

app.on("before-quit", async () => {
  updater?.dispose();
  ipcRegistration?.unregister();
  try {
    await closeApplicationState();
  } catch (e) {
    console.error("[OpenINTJ desktop] persist close failed:", e);
  }
});
