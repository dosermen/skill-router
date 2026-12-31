// skill-router: semantic skill routing at model dispatch time.
//
// On every "context" hook (agent loop model request) the <available_skills> block in the
// assembled system prompt is rewritten to keep the full description only for the TOP_K
// skills most similar to the latest user message; the remaining IDs stay as a one-line
// list so the model can still load any skill by id.
//
// Ranking: embedding cosine against an OpenAI-compatible endpoint (default local CPU server
// http://127.0.0.1:5041/v1/embeddings, Qwen3-Embedding-0.6B). Catalog vectors are cached;
// query vector is cached per text (the same user message repeats on every tool step of a turn).
// Both signals are fused (mode=hybrid, mem-recall parity): BM25 is min-max
// normalized over the candidate set, cosine contributes its raw value clamped
// to [0,1] (absolute confidence - min-max would stretch a 0.02 noise gap to the
// full range and drown out lexical evidence), then a weighted sum with
// W_COS/W_BM25, so an exact lexical hit lifts the right skill above semantic
// near-neighbours (top1-top2 margin = confidence). An all-equal BM25 range
// contributes 0 (no lexical evidence, mem audit).
// If the endpoint fails, the plugin backs off from embeddings for FAIL_COOLDOWN_MS and ranks lexically with
// BM25 over the skill ids/names/descriptions instead, so routing keeps working offline.
// If BM25 finds no lexical overlap at all, the prompt is left untouched (fail-open).
//
// Nothing is written outside the cache/log dir below.
//
// Env overrides (all read at call time, not import time, so integration tests
// can flip them per case - production env is stable for the process anyway):
//   SKILL_ROUTER_EMBED_URL / SKILL_ROUTER_EMBED_MODEL / SKILL_ROUTER_TOP_K
//   SKILL_ROUTER_LOG / SKILL_ROUTER_CACHE / SKILL_ROUTER_DISABLE (kill switch for A/B)
//   SKILL_ROUTER_HYBRID=0 (pure cosine, A/B) / SKILL_ROUTER_HYBRID_W_COS (default 0.65)
//   SKILL_ROUTER_ADAPTIVE_TOPK=0 (always keep TOP_K, A/B) / SKILL_ROUTER_KEEP_RATIO (default 0.8)
//
// Test surface: runHook(event) runs the context-hook body against a synthetic
// event; __resetStateForTests() clears cooldowns/catalog/query cache.
//
// Rollback: delete this file (plugin watcher unloads it).
import { Plugin } from "@opencode/plugin"
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { createHash } from "node:crypto"
import { homedir } from "node:os"
import { dirname, join } from "node:path"
import { request as httpRequest } from "node:http"
import { request as httpsRequest } from "node:https"

const BASE = join(homedir(), ".cache", "opencode", "skill-router")
const QUERY_TIMEOUT_MS = 12000
const CATALOG_TIMEOUT_MS = 240000
const FAIL_COOLDOWN_MS = 120000
const BM25_K1 = 1.5
const BM25_B = 0.75

const cfgEmbedUrl = () => process.env.SKILL_ROUTER_EMBED_URL || "http://127.0.0.1:5041/v1/embeddings"
const cfgEmbedModel = () => process.env.SKILL_ROUTER_EMBED_MODEL || "Qwen3-Embedding-0.6B"
const cfgTopK = () => {
  const v = Number(process.env.SKILL_ROUTER_TOP_K || 5)
  return Number.isFinite(v) && v >= 1 ? Math.floor(v) : 5
}
const cfgLog = () => process.env.SKILL_ROUTER_LOG || join(BASE, "skill-router.log")
const cfgCache = () => process.env.SKILL_ROUTER_CACHE || join(BASE, "cache.json")
const cfgCacheBust = () => process.env.SKILL_ROUTER_CACHE_BUST || ""
const cfgHybridOn = () => process.env.SKILL_ROUTER_HYBRID !== "0"
const cfgWCos = () => {
  const v = Number(process.env.SKILL_ROUTER_HYBRID_W_COS ?? 0.65)
  return Number.isFinite(v) && v >= 0 && v <= 1 ? v : 0.65
}
// Adaptive TOP_K: keep a full description only while score >= top1 * KEEP_RATIO
// (ids of the rest stay in the one-line list, so the model can still load them).
// Flat top (uncertain) -> keep all, skewed top (confident) -> keep 1-2.
const cfgAdaptiveOn = () => process.env.SKILL_ROUTER_ADAPTIVE_TOPK !== "0"
const cfgKeepRatio = () => {
  const v = Number(process.env.SKILL_ROUTER_KEEP_RATIO ?? 0.8)
  return Number.isFinite(v) && v > 0 && v <= 1 ? v : 0.8
}
// Import-time snapshot kept for API compatibility; runtime paths call cfgWCos().
export const W_COS = cfgWCos()

const BLOCK_RE = /Skills provide specialized instructions and workflows for specific tasks\.[\s\S]*?<\/available_skills>(?:\nOther available skills \(id only - load by id with the skill tool if relevant\):[^\n]*)?/
const SKILL_RE = /<skill>\s*<id>([^<]+)<\/id>\s*<name>([\s\S]*?)<\/name>\s*<description>([\s\S]*?)<\/description>\s*<\/skill>/g

export type SkillEntry = { id: string; name: string; desc: string }
export type RankedSkill = { s: SkillEntry; score: number }

// common Russian inflectional endings, longest first; stems shorter than 3 chars are kept
const RU_ENDINGS = [
  "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими",
  "ать", "ять", "ить", "еть", "уть", "ють",
  "ов", "ев", "ей", "ах", "ях", "ом", "ем", "ой", "ый", "ий",
  "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю",
  "а", "я", "о", "е", "ы", "и", "у", "ю", "ь",
]

function stem(tok: string): string {
  if (/^[a-z0-9]+$/.test(tok)) {
    return tok.length > 3 && tok.endsWith("s") && !tok.endsWith("ss") ? tok.slice(0, -1) : tok
  }
  for (const e of RU_ENDINGS) {
    if (tok.endsWith(e) && tok.length - e.length >= 3) return tok.slice(0, -e.length)
  }
  return tok
}

export function tokenize(text: string): string[] {
  const out: string[] = []
  const push = (raw: string): void => {
    const low = raw.toLowerCase()
    if (low.length < 2 && !/^[a-z0-9]$/.test(low)) return
    const t = stem(low)
    if (t.length >= 2 || /^[a-z0-9]$/.test(t)) out.push(t)
  }
  for (const rawTok of text.split(/[^\p{L}\p{N}]+/u)) {
    if (!rawTok) continue
    // camelCase/PascalCase identifiers: VkGraphicsPipelineCreateInfo -> vk, graphics, pipeline, create, info
    for (const part of rawTok.replace(/([a-z0-9])([A-Z])/g, "$1 $2").split(" ")) push(part)
  }
  return out
}

// Query expansion for the BM25 fallback: skill descriptions are mostly English while user
// messages are often Russian. Keys are stem() outputs; values are English terms added to the query.
const EXPANSION_WEIGHT = 0.8
const RECALL_EXPANSIONS: Record<string, string> = {
  провер: "check review",
  безопасност: "security",
  уязвимост: "vulnerability",
  аудит: "audit security",
  скилл: "skill",
  создай: "create",
  созд: "create",
  создан: "create",
  напиш: "write",
  напис: "write",
  найд: "find",
  найт: "find",
  поищ: "search find",
  поиск: "search find",
  ищи: "search find",
  интернет: "web internet",
  веб: "web",
  свеж: "fresh",
  новост: "news",
  видеокарт: "gpu",
  страниц: "page html",
  ссылк: "link reference",
  цитат: "citation",
  источник: "source",
  первоисточник: "source",
  исследован: "research",
  исследов: "research",
  обзор: "review overview",
  разведай: "research",
  лог: "log",
  ошибк: "error",
  ошибок: "error",
  проанализируй: "analyze",
  проанализиров: "analyze",
  анализ: "analyze",
  разбер: "analyze review",
  разберис: "analyze review",
  паттерн: "pattern",
  приложени: "application",
  сервис: "service",
  больш: "long",
  длинн: "long",
  прогон: "run",
  бенч: "benchmark",
  бенчмарк: "benchmark",
  сравн: "compare",
  дельт: "delta",
  регресси: "regression",
  регресс: "regression",
  метрик: "metric",
  шум: "noise",
  баг: "bug",
  падает: "fail crash",
  падают: "fail crash",
  падени: "fail crash",
  исключени: "exception error",
  причин: "root cause",
  диагностик: "diagnose",
  продиагностируй: "diagnose",
  медленн: "slow",
  тест: "test",
  рефактор: "refactor",
  отрефактор: "refactor",
  указател: "pointer",
  сыр: "raw",
  обработк: "handling",
  современн: "modern",
  идиом: "idiom",
  замен: "replace",
  плагин: "plugin",
  хук: "hook",
  скрипт: "script",
  пайплайн: "pipeline",
  зарепорт: "report bug",
  репорт: "report bug",
  шаг: "step",
  воспроизведени: "reproduce",
  код: "code",
  описан: "description",
  описани: "description",
  триггер: "trigger",
  триаж: "triage",
  открыт: "open",
  открытых: "open",
  назнач: "assign",
  приоритет: "priority",
  сигнатур: "signature structure command",
  синхронизаци: "synchronization sync",
  валидност: "valid usage",
  использовани: "usage",
  трекер: "tracker",
  задач: "task issue",
  тикет: "ticket issue",
  обсуждени: "discussion",
  критери: "criteria",
  приёмк: "acceptance",
  план: "plan",
  документаци: "documentation docs",
  оформ: "write format",
  агент: "agent",
  релиз: "release",
  завед: "create file",
  сделай: "create make",
}

export function expandQuery(tokens: string[]): Map<string, number> {
  const weighted = new Map<string, number>()
  for (const t of tokens) weighted.set(t, 1)
  for (const t of tokens) {
    const ex = RECALL_EXPANSIONS[t]
    if (!ex) continue
    for (const e of tokenize(ex)) {
      if (!weighted.has(e)) weighted.set(e, EXPANSION_WEIGHT)
    }
  }
  return weighted
}

function note(msg: string): void {
  try {
    const logPath = cfgLog()
    mkdirSync(dirname(logPath), { recursive: true })
    appendFileSync(logPath, `${new Date().toISOString()} ${msg}\n`)
  } catch {
    /* log is diagnostics only */
  }
}

function postJson(url: string, body: unknown, timeoutMs: number): Promise<any> {
  return new Promise((resolve, reject) => {
    const u = new URL(url)
    if (u.protocol !== "http:" && u.protocol !== "https:") {
      reject(new Error(`unsupported embed protocol: ${u.protocol}`))
      return
    }
    const payload = JSON.stringify(body)
    const request = u.protocol === "https:" ? httpsRequest : httpRequest
    const req = request(
      {
        hostname: u.hostname,
        port: Number(u.port) || (u.protocol === "https:" ? 443 : 80),
        path: u.pathname + u.search,
        method: "POST",
        headers: { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) },
        timeout: timeoutMs,
      },
      (res) => {
        const chunks: Buffer[] = []
        res.on("data", (c) => chunks.push(c))
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf-8")
          if ((res.statusCode ?? 0) < 200 || (res.statusCode ?? 0) >= 300) {
            reject(new Error(`embed http ${res.statusCode}: ${text.slice(0, 120)}`))
            return
          }
          try {
            resolve(JSON.parse(text))
          } catch (e) {
            reject(new Error(`embed bad json: ${String(e)}`))
          }
        })
      },
    )
    req.on("timeout", () => req.destroy(new Error(`embed timeout after ${timeoutMs}ms`)))
    req.on("error", (e) => reject(e))
    req.end(payload)
  })
}

async function embed(inputs: string[], timeoutMs = QUERY_TIMEOUT_MS): Promise<number[][]> {
  const json = await postJson(cfgEmbedUrl(), { model: cfgEmbedModel(), input: inputs }, timeoutMs)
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

export function cosine(a: number[], b: number[]): number {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 0
  let dot = 0
  let na = 0
  let nb = 0
  const n = a.length
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) return 0
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0
}

export function docText(s: SkillEntry): string {
  return `${s.id}\n${s.name}\n${s.desc}`
}

// Lexical BM25 ranking over id/name/description; used when embeddings are unavailable.
export function bm25Rank(skills: SkillEntry[], query: string): RankedSkill[] {
  const N = skills.length
  const docs = skills.map((s) => tokenize(docText(s)))
  const avgdl = docs.reduce((a, d) => a + d.length, 0) / Math.max(N, 1) || 1
  const df = new Map<string, number>()
  const tfs = docs.map((d) => {
    const m = new Map<string, number>()
    for (const t of d) m.set(t, (m.get(t) ?? 0) + 1)
    for (const t of m.keys()) df.set(t, (df.get(t) ?? 0) + 1)
    return m
  })
  const q = Array.from(expandQuery(Array.from(new Set(tokenize(query))).slice(0, 200)).entries())
  return skills.map((s, i) => {
    let score = 0
    const tfm = tfs[i]
    for (const [t, w] of q) {
      const tf = tfm.get(t)
      if (!tf) continue
      const n = df.get(t) ?? 0
      const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5))
      score += w * idf * ((tf * (BM25_K1 + 1)) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * (docs[i].length / avgdl))))
    }
    return { s, score }
  })
}

// Hybrid fusion (mem recall parity): BM25 min-max over the candidate set
// (relative lexical evidence; an all-equal range contributes 0 - no evidence,
// mem audit), cosine raw clamped to [0,1] (absolute confidence; min-max would
// stretch noise gaps and drown the lexical boost). Length mismatch ->
// defensive pure-cosine pass-through.
export function fuseHybrid(cos: number[], bm: number[], wCos: number = cfgWCos()): number[] {
  const n = cos.length
  if (!n || bm.length !== n) return cos.slice()
  const wBm = 1 - wCos
  let bmin = Infinity
  let bmax = -Infinity
  for (const b of bm) {
    if (b < bmin) bmin = b
    if (b > bmax) bmax = b
  }
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    const bn = bmax > bmin ? (bm[i] - bmin) / (bmax - bmin) : 0
    const cn = Math.min(1, Math.max(0, cos[i]))
    out.push(wCos * cn + wBm * bn)
  }
  return out
}

// How many of the (desc-sorted) top scores keep a full description: everything
// within `ratio` of top1. Non-positive top1 (pure-cosine negatives) -> keep all
// (uncertain, fail-open direction). Always at least 1.
export function adaptiveKeep(scores: number[], ratio: number): number {
  if (!scores.length) return 0
  const top1 = scores[0]
  if (!(top1 > 0)) return scores.length
  let k = 0
  for (const s of scores) {
    if (s >= top1 * ratio) k++
    else break
  }
  return Math.max(1, k)
}

// Stale-catalog guard: when the id set matches, the incoming block may still
// carry NEWER name/desc for a visible skill (its SKILL.md was edited) than the
// in-memory catalog. Sync visible entries into the catalog so ranking never
// uses pre-edit descriptions until a process restart. Returns true on change
// (the catalog vector cache re-keys itself off docText, so vectors follow).
export function refreshCatalog(catalog: SkillEntry[], visible: SkillEntry[]): boolean {
  const byId = new Map(catalog.map((s) => [s.id, s]))
  let changed = false
  for (const s of visible) {
    const e = byId.get(s.id)
    if (!e) continue
    if (e.name !== s.name || e.desc !== s.desc) {
      e.name = s.name
      e.desc = s.desc
      changed = true
    }
  }
  return changed
}

function loadVectors(skills: SkillEntry[]): Promise<number[][]> {
  const docs = skills.map(docText)
  const key = createHash("sha256")
    .update(cfgEmbedUrl() + "\u0000" + cfgEmbedModel() + "\u0000" + cfgCacheBust() + "\u0000" + docs.join("\u0000"))
    .digest("hex")
  const cachePath = cfgCache()
  try {
    const cached = JSON.parse(readFileSync(cachePath, "utf-8"))
    if (
      cached?.key === key
      && Array.isArray(cached.vecs)
      && cached.vecs.length === docs.length
      && cached.vecs.every((v: unknown) =>
        Array.isArray(v)
        && v.length > 0
        && v.every((x) => typeof x === "number" && Number.isFinite(x)),
      )
      && cached.vecs.every((v) => v.length === cached.vecs[0].length)
    ) {
      return Promise.resolve(cached.vecs as number[][])
    }
  } catch {
    /* no cache yet */
  }
  return embed(docs, CATALOG_TIMEOUT_MS).then((vecs) => {
    try {
      mkdirSync(dirname(cachePath), { recursive: true })
      writeFileSync(cachePath, JSON.stringify({ key, vecs }))
    } catch {
      /* cache is optional */
    }
    return vecs
  })
}

// last query -> vector cache (same user message repeats on every tool step of a turn).
// Keyed by endpoint+model+bust as well as by text: flipping SKILL_ROUTER_EMBED_URL
// mid-process must not reuse a vector produced by the old endpoint (same guard
// as the catalog cache key). The embed INPUT stays the plain query text.
const queryCache = new Map<string, number[]>()

async function queryVector(text: string): Promise<number[]> {
  const input = text.slice(0, 2000)
  const key = cfgEmbedUrl() + "\u0000" + cfgEmbedModel() + "\u0000" + cfgCacheBust() + "\u0000" + input
  const hit = queryCache.get(key)
  if (hit) return hit
  const [vec] = await embed([input], QUERY_TIMEOUT_MS)
  if (!vec) throw new Error("empty query vector")
  if (queryCache.size >= 64) queryCache.delete(queryCache.keys().next().value as string)
  queryCache.set(key, vec)
  return vec
}

function lastUserText(messages: any): string {
  if (!Array.isArray(messages)) return ""
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (!m || m.role !== "user") continue
    const c = m.content
    if (typeof c === "string" && c.trim()) return c.trim()
    if (Array.isArray(c)) {
      const parts: string[] = []
      for (const p of c) {
        if (p?.type === "text" && typeof p.text === "string" && p.text.trim()) parts.push(p.text.trim())
      }
      if (parts.length) return parts.join("\n").trim()
    }
  }
  return ""
}

let skipUntil = 0
let embedDownUntil = 0
let knownCatalog: SkillEntry[] | null = null
let knownCatalogIds = ""

async function rankSkills(skills: SkillEntry[], query: string): Promise<{ ranked: RankedSkill[]; mode: string } | null> {
  if (Date.now() >= embedDownUntil) {
    try {
      const qvec = await queryVector(query)
      const vecs = await loadVectors(skills)
      if (vecs.some((v) => v.length !== qvec.length)) throw new Error("embedding dimensions differ")
      const cosScores = skills.map((s, i) => cosine(qvec, vecs[i] ?? []))
      if (cfgHybridOn()) {
        const bmScores = bm25Rank(skills, query).map((r) => r.score)
        const fused = fuseHybrid(cosScores, bmScores, cfgWCos())
        const ranked = skills.map((s, i) => ({ s, score: fused[i] }))
        ranked.sort((a, b) => b.score - a.score)
        return { ranked, mode: "hybrid" }
      }
      const ranked = skills.map((s, i) => ({ s, score: cosScores[i] }))
      ranked.sort((a, b) => b.score - a.score)
      return { ranked, mode: "embedding" }
    } catch (err) {
      embedDownUntil = Date.now() + FAIL_COOLDOWN_MS
      note(`embed failed -> BM25 fallback (cooldown ${Math.round(FAIL_COOLDOWN_MS / 1000)}s): ${err}`)
    }
  }
  const ranked = bm25Rank(skills, query).sort((a, b) => b.score - a.score)
  if (!ranked.length || ranked[0].score <= 0) {
    note("bm25 fallback: no lexical match, prompt left untouched")
    return null
  }
  return { ranked, mode: "bm25" }
}

// The "context" hook body, exported so integration tests can drive it with a
// synthetic event (system parts + messages) without a live OpenCode session.
export async function runHook(event: any): Promise<void> {
  try {
    if (process.env.SKILL_ROUTER_DISABLE) return
    if (Date.now() < skipUntil) return
    const topK = cfgTopK()
    const sys: any[] = event?.system ?? []
    let part: any
    let match: RegExpExecArray | null = null
    for (const s of sys) {
      if (typeof s?.text !== "string") continue
      const mm = BLOCK_RE.exec(s.text)
      if (mm) {
        part = s
        match = mm
        break
      }
    }
    if (!part || !match) return
    const block = match[0]
    let skills: SkillEntry[] = []
    const re = new RegExp(SKILL_RE.source, "g")
    let sm: RegExpExecArray | null
    while ((sm = re.exec(block))) {
      skills.push({ id: sm[1].trim(), name: sm[2].trim(), desc: sm[3].trim() })
    }

    const restMatch = /\nOther available skills \(id only - load by id with the skill tool if relevant\): ([^\n]*)/.exec(block)
    const restIds = restMatch
      ? restMatch[1].split(",").map((id) => id.trim()).filter(Boolean)
      : []
    const visibleIds = new Set([...skills.map((s) => s.id), ...restIds])
    const visibleIdsKey = [...visibleIds].sort().join("\u0000")
    if (knownCatalog && restIds.length && knownCatalogIds === visibleIdsKey) {
      if (refreshCatalog(knownCatalog, skills)) note(`catalog refreshed (${skills.length} visible entries re-synced, desc may have changed)`)
      skills = knownCatalog
    } else if (skills.length > topK) {
      knownCatalog = [...skills, ...restIds.map((id) => {
        const existing = skills.find((s) => s.id === id)
        return existing ?? { id, name: id, desc: "" }
      })]
      knownCatalogIds = [...new Set(knownCatalog.map((s) => s.id))].sort().join("\u0000")
    }

    if (skills.length <= topK) return

    const query = lastUserText(event.messages)
    if (!query) return
    const result = await rankSkills(skills, query)
    if (!result) return
    const scored = result.ranked
    const top = scored.slice(0, topK)
    const keepN = Math.min(cfgAdaptiveOn() ? adaptiveKeep(top.map((t) => t.score), cfgKeepRatio()) : top.length, top.length)
    const kept = top.slice(0, keepN)
    const rest = scored.slice(keepN)

    const head = block.slice(0, block.indexOf("<available_skills>") + "<available_skills>".length)
    const topXml = kept
      .map(
        ({ s }) =>
          `  <skill>\n    <id>${s.id}</id>\n    <name>${s.name}</name>\n    <description>${s.desc}</description>\n  </skill>`,
      )
      .join("\n")
    const restLine = rest.length
      ? `\nOther available skills (id only - load by id with the skill tool if relevant): ${rest.map((r) => r.s.id).join(", ")}\n`
      : "\n"
    const newBlock = `${head}\n${topXml}\n</available_skills>${restLine}`

    part.text = part.text.replace(block, newBlock)
    note(
      `mode=${result.mode} query="${query.replace(/\s+/g, " ").slice(0, 90)}" top=${top.map((t) => `${t.s.id}:${t.score.toFixed(2)}`).join(",")} margin=${(top[0].score - (top[1]?.score ?? 0)).toFixed(2)} keepK=${keepN}/${top.length} block ${block.length}->${newBlock.length} chars`,
    )
  } catch (err) {
    skipUntil = Date.now() + FAIL_COOLDOWN_MS
    note(`hook failed (fail-open, cooldown ${Math.round(FAIL_COOLDOWN_MS / 1000)}s): ${err}`)
  }
}

// Test-only: drop all module state so each integration case starts clean
// (cooldowns, the in-memory catalog, the query-vector cache).
export function __resetStateForTests(): void {
  skipUntil = 0
  embedDownUntil = 0
  knownCatalog = null
  knownCatalogIds = ""
  queryCache.clear()
}

export default Plugin.define({
  id: "skill-router",
  async setup(ctx) {
    note("plugin setup (re)loaded")
    const registration = await ctx.session.hook("context", runHook)
    return () => {
      void registration.dispose()
    }
  },
})
