/**
 * I6 product harness: high-risk write_file → PendingApprovalBroker → approve+grant → second write continues.
 */
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ChatMessage, ChatOptions, LlmClient, LlmStatus } from "@openintj/core";
import { afterAll, describe, expect, it } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";

const roots: string[] = [];
afterAll(() => {
  for (const d of roots) {
    try {
      rmSync(d, { recursive: true, force: true });
    } catch {
      // ignore
    }
  }
});

class ScriptedWriteLlm implements LlmClient {
  readonly name = "i6-scripted";
  step = 0;

  async chat(_messages: ChatMessage[], _opts?: ChatOptions): Promise<string> {
    this.step += 1;
    if (this.step === 1) {
      return [
        "Thought: need to write the smoke file",
        "Action: write_file",
        'Action-Input: {"path":"i6/approval-smoke.md","content":"I6 grant path ok"}',
      ].join("\n");
    }
    if (this.step === 2) {
      return [
        "Thought: write second file under grant scope",
        "Action: write_file",
        'Action-Input: {"path":"i6/second.md","content":"I6 second under grant"}',
      ].join("\n");
    }
    return "Thought: done\nFINAL: I6 complete";
  }

  async visionChat(
    messages: ChatMessage[],
    _image: { base64: string; mimeType: string },
    opts?: ChatOptions,
  ): Promise<string> {
    return this.chat(messages, opts);
  }

  getStatus(): LlmStatus {
    return {
      provider: "mock",
      model: "i6-scripted",
      available: true,
      mode: "mock",
      status: "connected",
      visionSupported: false,
    };
  }
}

describe("I6 governance approval (desktop)", () => {
  it(
    "write_file parks → approve+grant → second write continues without new pending",
    async () => {
      const root = mkdtempSync(join(tmpdir(), "openintj-i6-"));
      roots.push(root);
      const llm = new ScriptedWriteLlm();
      const agent = await assembleDesktopAgent({
        llmProvider: "mock",
        embedProvider: "mock",
        workspaceDir: root,
        approvalRisks: ["write"],
        persistMemory: false,
        maxTaoIterations: 6,
      });
      expect(agent.approvals).toBeTruthy();

      let decided = 0;
      const poller = setInterval(() => {
        const pending = agent.approvals?.listPending() ?? [];
        for (const req of pending) {
          const path = typeof req.params["path"] === "string" ? (req.params["path"] as string) : "";
          const scope = path.includes("/") ? path.slice(0, path.lastIndexOf("/") + 1) : "i6/";
          const ok = agent.approvals!.decide(req.id, {
            decision: "approved",
            grant: { scope, ttlMs: 3_600_000 },
          });
          if (ok) decided += 1;
        }
      }, 30);

      try {
        const result = await agent.run("请写入 i6/approval-smoke.md 然后写入 i6/second.md", {
          llm,
        });
        const f1 = join(root, "i6", "approval-smoke.md");
        const f2 = join(root, "i6", "second.md");
        expect(existsSync(f1)).toBe(true);
        expect(readFileSync(f1, "utf8")).toContain("I6 grant path ok");
        expect(existsSync(f2)).toBe(true);
        expect(readFileSync(f2, "utf8")).toContain("I6 second under grant");
        expect(decided).toBeGreaterThanOrEqual(1);
        // First approve mints grant; second write should not leave pending.
        expect(agent.approvals!.listPending()).toHaveLength(0);
        expect(agent.grants.list().length).toBeGreaterThanOrEqual(1);
        expect(agent.grants.list()[0]?.tool).toBe("write_file");
        expect(result.status).toBe("completed");
      } finally {
        clearInterval(poller);
        await agent.close?.();
      }
    },
    60_000,
  );
});
