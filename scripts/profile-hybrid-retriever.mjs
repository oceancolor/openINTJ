#!/usr/bin/env node
/**
 * P2-8 / P3-8 gate: micro-benchmark hybrid retrieval scoring.
 *
 * Modes:
 *   1) synthetic cosine loop (always)
 *   2) real HybridRetriever index+search when taskpool dist is buildable
 *
 * Heuristic: suggestRust only if a single query's scoring path averages >200ms
 * at the requested N (CPU-bound signal). Otherwise keep Rust deferred.
 *
 * Usage:
 *   node scripts/profile-hybrid-retriever.mjs [N=20000] [rounds=5]
 *   node scripts/profile-hybrid-retriever.mjs 50000 3 --real
 */
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");
const args = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const flags = new Set(process.argv.slice(2).filter((a) => a.startsWith("--")));
const N = Number.parseInt(args[0] ?? "20000", 10);
const rounds = Number.parseInt(args[1] ?? "5", 10);
const DIM = 64;
const wantReal = flags.has("--real") || flags.has("--hybrid");

const randVec = () => {
  const v = new Float64Array(DIM);
  for (let i = 0; i < DIM; i++) v[i] = Math.random() * 2 - 1;
  return v;
};

const cosine = (a, b) => {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d === 0 ? 0 : dot / d;
};

const profileSynthetic = () => {
  const docs = Array.from({ length: N }, () => randVec());
  const query = randVec();
  const times = [];
  for (let r = 0; r < rounds; r++) {
    const t0 = performance.now();
    let best = -Infinity;
    for (const doc of docs) {
      const s = cosine(query, doc);
      if (s > best) best = s;
    }
    times.push(performance.now() - t0);
  }
  const avg = times.reduce((a, b) => a + b, 0) / times.length;
  return {
    mode: "synthetic-cosine",
    N,
    rounds,
    dim: DIM,
    avgMs: Number(avg.toFixed(3)),
    msPerDoc: Number((avg / N).toFixed(6)),
    timesMs: times.map((t) => Number(t.toFixed(3))),
    suggestRust: avg > 200,
  };
};

const profileRealHybrid = async () => {
  const require = createRequire(import.meta.url);
  let HybridRetriever;
  try {
    // Prefer built package (workspace consumers use dist).
    const mod = await import(
      pathToFileURL(resolve(root, "ts/packages/taskpool/dist/hybrid-retriever.js")).href
    );
    HybridRetriever = mod.HybridRetriever;
  } catch {
    try {
      HybridRetriever = require(resolve(root, "ts/packages/taskpool/dist/hybrid-retriever.js"))
        .HybridRetriever;
    } catch (error) {
      return {
        mode: "hybrid-retriever",
        skipped: true,
        reason: `taskpool dist missing/unreadable: ${error instanceof Error ? error.message : String(error)}`,
        suggestRust: false,
      };
    }
  }

  const words = ["alpha", "beta", "gamma", "delta", "epsilon", "memory", "task", "plan", "agent"];
  const docs = Array.from({ length: N }, (_, i) => {
    const text = Array.from(
      { length: 12 },
      () => words[Math.floor(Math.random() * words.length)],
    ).join(" ");
    return {
      id: `d${i}`,
      text,
      vector: Array.from(randVec()),
    };
  });
  const queryText = "memory task plan agent alpha";
  const queryVector = Array.from(randVec());

  const retriever = new HybridRetriever();
  const indexT0 = performance.now();
  retriever.index(docs);
  const indexMs = performance.now() - indexT0;

  const times = [];
  for (let r = 0; r < rounds; r++) {
    const t0 = performance.now();
    // HybridRetriever.search(query, queryVector, topK)
    retriever.search(queryText, queryVector, 10);
    times.push(performance.now() - t0);
  }
  const avg = times.reduce((a, b) => a + b, 0) / times.length;
  return {
    mode: "hybrid-retriever",
    N,
    rounds,
    dim: DIM,
    indexMs: Number(indexMs.toFixed(3)),
    avgSearchMs: Number(avg.toFixed(3)),
    msPerDocSearch: Number((avg / N).toFixed(6)),
    timesMs: times.map((t) => Number(t.toFixed(3))),
    suggestRust: avg > 200 || indexMs > 500,
  };
};

const synthetic = profileSynthetic();
const report = {
  gate: "P3-8",
  synthetic,
  suggestRust: synthetic.suggestRust,
  note: synthetic.suggestRust
    ? "Scoring looks heavy at this N — consider napi-rs for the hot loop only after confirming with --real."
    : "Not obviously CPU-bound at this N — P3-8 remains deferred (TS + Lance FTS ok).",
};

if (wantReal) {
  report.real = await profileRealHybrid();
  report.suggestRust = Boolean(report.synthetic.suggestRust || report.real?.suggestRust);
  if (report.real?.suggestRust) {
    report.note =
      "Real HybridRetriever path crossed the heuristic — profile production corpus before napi-rs.";
  } else if (!report.suggestRust) {
    report.note =
      "Synthetic + real HybridRetriever both under threshold — P3-8 remains deferred.";
  }
}

process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
