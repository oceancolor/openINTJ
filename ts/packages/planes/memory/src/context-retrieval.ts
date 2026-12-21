import {
  type EmbeddingProvider,
  type MemoryFragment,
  embedRetrievalQuery,
  tokenizeLexical,
} from "@openintj/core";
import type { RankedMemory, RetrieveOptions } from "./retriever.js";

// A common question word or a shared part of a decimal/version is weak evidence.
// Keep the public search tokenizer and its ranking independent of prompt selection.
const filler = new Set([
  "怎么",
  "么样",
  "怎样",
  "如何",
  "什么",
  "是否",
  "一次",
  "哪个",
  "我的",
  "用户",
  "可以",
  "一下",
  "the",
  "a",
  "an",
  "to",
  "of",
  "for",
  "in",
  "on",
  "is",
  "are",
  "my",
  "what",
  "how",
  "do",
  "i",
]);

// For a short Chinese question, allow separated keywords ("我家的猫" vs
// "家里养了一只橘猫"). A single shared character in a sentence is too noisy.
const shortChineseTerms = (query: string): string[] => {
  if (query.length > 10 || !/^[\p{Script=Han}\s\p{P}]+$/u.test(query)) return [];
  const keywords = query.replace(/怎么样|怎么|如何|什么|哪个|[的了是我你在吗呢吧请]/gu, "");
  const terms = new Set(keywords.match(/\p{Script=Han}/gu) ?? []);
  return terms.size >= 2 ? [...terms] : [];
};

const evidenceTerms = (text: string): string[] => {
  const normalized = text.normalize("NFKC").toLowerCase();
  const number = /(?<![\w.])[+-]?v?\d+(?:\.\d+)*\b/g;
  const versions = normalized.match(number) ?? [];
  const words = tokenizeLexical(normalized.replace(number, " "));
  return [...versions, ...words.filter((word) => !filler.has(word))];
};

export const contextQueryVector = async (
  embedder: EmbeddingProvider,
  query: string,
): Promise<readonly number[]> => {
  // SHA-256 of the entire string provides no semantic signal, even at high cosine.
  if (embedder.name === "simple-sha256") return [];
  try {
    const vector = await embedRetrievalQuery(embedder, query);
    if (vector.length === embedder.dimension && vector.every(Number.isFinite)) return vector;
  } catch {
    // During a provider outage the existing text index is still usable.
  }
  return [];
};

// E5-small similarities cluster in a narrow band. Only compare raw cosines
// from this query's eligible pool. Ranking scores include unrelated boosts.
// Half the lead over the strongest alternative can move the cutoff by at
// most 0.02 in either direction. A lone vector or a tie earns no bonus.
const e5Threshold = (pool: readonly RankedMemory[], base: number) => {
  let first = 0;
  let second = 0;
  for (const { components } of pool) {
    const score = components.relevance;
    if (!Number.isFinite(score) || score <= 0) continue;
    if (score > first) {
      second = first;
      first = score;
    } else if (score > second) second = score;
  }
  return (score: number) => {
    if (!second) return base;
    const competitor = score === first ? second : first;
    const adjustment = Math.max(-0.02, Math.min(0.02, (score - competitor) / 2));
    return base - adjustment;
  };
};

export const contextMatch = (
  query: string,
  minSimilarity: number,
  e5Pool?: readonly RankedMemory[],
) => {
  const literal = query.trim().normalize("NFKC").toLowerCase();
  if (/^[+-]?v?\d+(?:\.\d+)*$/.test(literal)) {
    return (fragment: MemoryFragment) => evidenceTerms(fragment.content).includes(literal);
  }
  const terms = new Set(evidenceTerms(query));
  const shortTerms = shortChineseTerms(query);
  const threshold = e5Pool ? e5Threshold(e5Pool, minSimilarity) : () => minSimilarity;
  return (fragment: MemoryFragment, cosine: number): boolean => {
    if (Number.isFinite(cosine) && cosine > 0 && cosine >= threshold(cosine)) return true;
    if (shortTerms.length && shortTerms.every((term) => fragment.content.includes(term)))
      return true;
    return evidenceTerms(fragment.content).some((word) => terms.has(word));
  };
};

export type ContextCandidates = (
  query: string,
  opts: RetrieveOptions & Required<Pick<RetrieveOptions, "accept" | "queryEmbedding">>,
) => Promise<RankedMemory[]>;

// Structural port for the session index. Use the raw cosine for admission:
// even a completely unrelated top hit can have a normalized score of 1.
interface HybridHit {
  doc: { id: string };
  score: number;
  components: { vector: number; bm25: number };
}

interface HybridContextIndex {
  search(
    query: string,
    vector: readonly number[],
    opts: { topK: number; filter: (hit: HybridHit) => boolean },
  ): HybridHit[];
}

export const hybridContextCandidates =
  (
    store: { readonly all: readonly MemoryFragment[] },
    index: HybridContextIndex,
  ): ContextCandidates =>
  async (query, opts) => {
    const byId = new Map(store.all.map((f) => [f.fragmentId, f]));
    const hits = index.search(query, opts.queryEmbedding, {
      topK: opts.topK ?? 6,
      filter: (hit) => {
        const fragment = byId.get(hit.doc.id);
        return !!fragment && opts.accept(fragment, hit.components.vector);
      },
    });
    return hits.map((hit) => {
      const fragment = byId.get(hit.doc.id)!;
      const tagged = opts.taskType && fragment.taskTags.includes(opts.taskType);
      return {
        fragment,
        score: tagged ? hit.score * 1.3 : hit.score,
        components: { relevance: hit.components.vector, keyword: hit.components.bm25, recency: 0 },
      };
    });
  };
