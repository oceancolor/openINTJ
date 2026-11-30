#!/usr/bin/env node
/**
 * P2-8 gate: micro-benchmark HybridRetriever-like scoring to see if a Rust
 * hotspot is justified. This is a synthetic cosine+BM25-ish loop — not a
 * substitute for production Lance profiles, but enough to refuse Rust without
 * evidence of CPU-bound scoring at N docs.
 *
 * Usage: node scripts/profile-hybrid-retriever.mjs [N=20000] [rounds=5]
 */
const N = Number.parseInt(process.argv[2] ?? "20000", 10);
const rounds = Number.parseInt(process.argv[3] ?? "5", 10);
const DIM = 64;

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
const msPerDoc = avg / N;
const report = {
  N,
  rounds,
  dim: DIM,
  avgMs: Number(avg.toFixed(3)),
  msPerDoc: Number(msPerDoc.toFixed(6)),
  timesMs: times.map((t) => Number(t.toFixed(3))),
  /** Heuristic: only consider Rust if scoring alone is clearly heavy at this N. */
  suggestRust: avg > 200,
  note:
    avg > 200
      ? "Scoring looks heavy at this N — profile real HybridRetriever before napi-rs."
      : "Not obviously CPU-bound at this N — P2-8 remains deferred (TS + Lance FTS ok).",
};

process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
