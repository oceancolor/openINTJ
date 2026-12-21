import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, it } from "vitest";
import { compareIntjAb } from "./intj-ab-report.js";

it.runIf(process.env.INTJ_AB_COMPARE_DIR)(
  "replays two recorded desktop runs using the frozen scorer",
  () => {
    const dir = process.env.INTJ_AB_COMPARE_DIR!;
    const read = (name: string) => JSON.parse(readFileSync(join(dir, name), "utf8"));
    const report = compareIntjAb(read("baseline.json"), read("candidate.json"));
    for (const [file, expected] of [
      ["./intj-ab-cases.ts", report.config.fixtureHash],
      ["./intj-ab.live.spec.ts", report.config.harnessHash],
    ] as const) {
      const actual = createHash("sha256")
        .update(readFileSync(new URL(file, import.meta.url)))
        .digest("hex");
      expect(actual, `Measurement source changed: ${file}`).toBe(expected);
    }
    writeFileSync(join(dir, "report.json"), JSON.stringify(report, null, 2), { flag: "wx" });
    console.info(report.delta);
  },
);
