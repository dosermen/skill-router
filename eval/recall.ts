// Offline routing-quality eval: recall@K / MRR of embedding vs BM25 vs hybrid (RRF)
// on a fixed query set (eval/queries.json).
//
// Usage (Bun):
//   bun run eval/recall.ts <skills-block.txt> [queries.json]
//
// <skills-block.txt> is the text of the <available_skills> block (or any text containing it),
// e.g. dumped from a real system prompt. The embedding catalog and query vectors are cached
// in eval/.embed-cache.json (gitignored).
//
// Env: SKILL_ROUTER_EMBED_URL, SKILL_ROUTER_EMBED_MODEL, SKILL_ROUTER_EVAL_SKILLS.
import { readFileSync, writeFileSync, existsSync } from "node:fs"
import { createHash } from "node:crypto"
import { dirname, join, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { bm25Rank, cosine, docText, type SkillEntry } from "../skill-router.ts"

const HERE = dirname(fileURLToPath(import.meta.url))
const EMBED_URL = process.env.SKILL_ROUTER_EMBED_URL || "http://127.0.0.1:5041/v1/embeddings"
const EMBED_MODEL = process.env.SKILL_ROUTER_EMBED_MODEL || "Qwen3-Embedding-0.6B"
const CACHE = join(HERE, ".embed-cache.json")
const CACHE_BUST = process.env.SKILL_ROUTER_CACHE_BUST || ""

const skillsPath = process.argv[2] || process.env.SKILL_ROUTER_EVAL_SKILLS
if (!skillsPath) {
  console.error("usage: bun run eval/recall.ts <skills-block.txt> [queries.json]")
  process.exit(2)
}
const queriesPath = process.argv[3] || join(HERE, "queries.json")

const SKILL_RE = /<skill>\s*<id>([^<]+)<\/id>\s*<name>([\s\S]*?)<\/name>\s*<description>([\s\S]*?)<\/description>\s*<\/skill>/g
const raw = readFileSync(resolve(skillsPath), "utf-8")
const skills: SkillEntry[] = []
for (const m of raw.matchAll(SKILL_RE)) {
  skills.push({ id: m[1].trim(), name: m[2].trim(), desc: m[3].trim() })
}
if (!skills.length) {
  console.error(`no <skill> entries found in ${skillsPath}`)
  process.exit(2)
}

type QueryItem = { q: string; expect: string[] }
const queries: QueryItem[] = JSON.parse(readFileSync(resolve(queriesPath), "utf-8"))
for (const item of queries) {
  for (const id of item.expect) {
    if (!skills.some((s) => s.id === id)) {
      console.error(`query expects unknown skill "${id}": ${item.q}`)
      process.exit(2)
    }
  }
}

async function embed(inputs: string[], timeoutMs = 240000): Promise<number[][]> {
  const res = await fetch(EMBED_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: EMBED_MODEL, input: inputs }),
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) throw new Error(`embed http ${res.status}`)
  const json: any = await res.json()
  const data: any[] = Array.isArray(json?.data) ? json.data : []
  if (data.length !== inputs.length) throw new Error(`embed count ${data.length} != ${inputs.length}`)
  return data
    .slice()
    .sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
    .map((d) => {
      const vector = d?.embedding
      if (!Array.isArray(vector) || !vector.length || !vector.every((x: unknown) => typeof x === "number" && Number.isFinite(x))) {
        throw new Error("embed returned an invalid embedding")
      }
      return vector as number[]
    })
}

type Cache = { key: string; vecs: Record<string, number[]> }
const docs = skills.map(docText)
const key = createHash("sha256")
  .update(EMBED_URL + "\u0000" + EMBED_MODEL + "\u0000" + CACHE_BUST + "\u0000" + docs.join("\u0000") + "\u0000" + queries.map((x) => x.q).join("\u0000"))
  .digest("hex")
let cache: Cache = { key: "", vecs: {} }
try {
  if (existsSync(CACHE)) {
    const parsed: unknown = JSON.parse(readFileSync(CACHE, "utf-8"))
    if (parsed && typeof parsed === "object" && "vecs" in parsed && parsed.vecs && typeof parsed.vecs === "object") {
      cache = parsed as Cache
    }
  }
} catch {
  /* ignore broken cache */
}
function validVector(value: unknown): value is number[] {
  return Array.isArray(value) && value.length > 0 && value.every((x) => typeof x === "number" && Number.isFinite(x))
}

if (cache.key !== key || !cache.vecs || typeof cache.vecs !== "object") cache = { key, vecs: {} }
for (const [cacheKey, vector] of Object.entries(cache.vecs)) {
  if (!validVector(vector)) delete cache.vecs[cacheKey]
}
const cacheDimensions = new Set(Object.values(cache.vecs).filter(validVector).map((vector) => vector.length))
if (cacheDimensions.size > 1) cache = { key: "", vecs: {} }
const missingDocs = docs.filter((d) => !validVector(cache.vecs["doc:" + d]))
const missingQueries = queries.map((x) => x.q).filter((q) => !validVector(cache.vecs["q:" + q]))
if (missingDocs.length) {
  const chunk = missingDocs.slice(0, 32)
  const vecs = await embed(chunk)
  chunk.forEach((d, i) => (cache.vecs["doc:" + d] = vecs[i]))
  if (missingDocs.length > chunk.length) {
    const rest = missingDocs.slice(chunk.length)
    const vecs2 = await embed(rest)
    rest.forEach((d, i) => (cache.vecs["doc:" + d] = vecs2[i]))
  }
  writeFileSync(CACHE, JSON.stringify(cache))
}
if (missingQueries.length) {
  for (let off = 0; off < missingQueries.length; off += 16) {
    const chunk = missingQueries.slice(off, off + 16)
    process.stderr.write(`embedding queries ${off + 1}-${off + chunk.length}/${missingQueries.length}...\n`)
    const vecs = await embed(chunk)
    chunk.forEach((q, i) => (cache.vecs["q:" + q] = vecs[i]))
  }
  writeFileSync(CACHE, JSON.stringify(cache))
}
const docVecs = docs.map((d) => cache.vecs["doc:" + d])

function rankEmbedding(q: string): string[] {
  const qv = cache.vecs["q:" + q]
  return skills
    .map((s, i) => ({ id: s.id, score: cosine(qv, docVecs[i]) }))
    .sort((a, b) => b.score - a.score)
    .map((x) => x.id)
}

function rankBm25(q: string): string[] {
  return bm25Rank(skills, q)
    .sort((a, b) => b.score - a.score)
    .map((x) => x.s.id)
}

function rankRrf(q: string, k = 60): string[] {
  const a = rankEmbedding(q)
  const b = rankBm25(q)
  const score = new Map<string, number>()
  a.forEach((id, i) => score.set(id, (score.get(id) ?? 0) + 1 / (k + i + 1)))
  b.forEach((id, i) => score.set(id, (score.get(id) ?? 0) + 1 / (k + i + 1)))
  return [...score.entries()].sort((x, y) => y[1] - x[1]).map((x) => x[0])
}

type Metrics = { mode: string; r1: number; r3: number; r5: number; mrr: number; misses: string[] }

function evaluate(mode: string, rank: (q: string) => string[]): Metrics {
  let r1 = 0
  let r3 = 0
  let r5 = 0
  let mrr = 0
  const misses: string[] = []
  for (const item of queries) {
    const ranked = rank(item.q)
    const rankOf = (id: string) => ranked.indexOf(id) + 1
    const first = Math.min(...item.expect.map(rankOf).filter((n) => n > 0))
    if (first === 1) r1++
    if (first <= 3) r3++
    if (first <= 5) r5++
    if (first <= 5) mrr += 1 / first
    if (!(first >= 1 && first <= 5)) {
      misses.push(`  [${item.expect.join("|")}] top5=${ranked.slice(0, 5).join(",")}  «${item.q}»`)
    }
  }
  const n = queries.length
  return { mode, r1: r1 / n, r3: r3 / n, r5: r5 / n, mrr: mrr / n, misses }
}

const results = [
  evaluate("embedding", rankEmbedding),
  evaluate("bm25", rankBm25),
  evaluate("hybrid-rrf", (q) => rankRrf(q)),
]

console.log(`skills=${skills.length} queries=${queries.length} k=5 (hit = any expected skill in top-5)\n`)
console.log("mode         R@1     R@3     R@5     MRR@5")
for (const r of results) {
  console.log(
    `${r.mode.padEnd(12)} ${(r.r1 * 100).toFixed(1).padStart(5)}%  ${(r.r3 * 100).toFixed(1).padStart(5)}%  ${(r.r5 * 100).toFixed(1).padStart(5)}%  ${r.mrr.toFixed(3)}`,
  )
}
for (const r of results) {
  if (!r.misses.length) continue
  console.log(`\nmisses (${r.mode}, ${r.misses.length}):`)
  for (const m of r.misses) console.log(m)
}
