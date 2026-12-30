// skill-router: semantic skill routing at model dispatch time.
//
// On every "context" hook (agent loop model request) the <available_skills> block in the
// assembled system prompt is rewritten to keep the full description only for the TOP_K
// skills most similar (embedding cosine) to the latest user message; the remaining IDs
// stay as a one-line list so the model can still load any skill by id.
//
// Embeddings: local endpoint (default http://127.0.0.1:5031/v1/embeddings, Qwen3-Embedding-0.6B
// over adb-forward). Catalog vectors are cached; query vector is cached per text (the same
// user message repeats on every tool step of a turn). If the endpoint fails, the plugin
// backs off for FAIL_COOLDOWN_MS and leaves the original prompt untouched (fail-open).
//
// Nothing is written outside the cache/log dir below.
//
// Env overrides:
//   SKILL_ROUTER_EMBED_URL / SKILL_ROUTER_EMBED_MODEL / SKILL_ROUTER_TOP_K
//   SKILL_ROUTER_LOG / SKILL_ROUTER_CACHE
//
// Rollback: delete this file (plugin watcher unloads it).
import { Plugin } from "@opencode/plugin"
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { createHash } from "node:crypto"
import { homedir } from "node:os"
import { dirname, join } from "node:path"
import { request as httpRequest } from "node:http"

const EMBED_URL = process.env.SKILL_ROUTER_EMBED_URL || "http://127.0.0.1:5031/v1/embeddings"
const EMBED_MODEL = process.env.SKILL_ROUTER_EMBED_MODEL || "Qwen3-Embedding-0.6B"
const TOP_K = Math.max(1, Number(process.env.SKILL_ROUTER_TOP_K || 5))
const BASE = join(homedir(), ".cache", "opencode", "skill-router")
const LOG = process.env.SKILL_ROUTER_LOG || join(BASE, "skill-router.log")
const CACHE = process.env.SKILL_ROUTER_CACHE || join(BASE, "cache.json")
const QUERY_TIMEOUT_MS = 12000
const CATALOG_TIMEOUT_MS = 240000
const FAIL_COOLDOWN_MS = 120000

const BLOCK_RE = /Skills provide specialized instructions and workflows for specific tasks\.[\s\S]*?<\/available_skills>/
const SKILL_RE = /<skill>\s*<id>([^<]+)<\/id>\s*<name>([\s\S]*?)<\/name>\s*<description>([\s\S]*?)<\/description>\s*<\/skill>/g

type SkillEntry = { id: string; name: string; desc: string }

function note(msg: string): void {
  try {
    mkdirSync(dirname(LOG), { recursive: true })
    appendFileSync(LOG, `${new Date().toISOString()} ${msg}\n`)
  } catch {
    /* log is diagnostics only */
  }
}

function postJson(url: string, body: unknown, timeoutMs: number): Promise<any> {
  return new Promise((resolve, reject) => {
    const u = new URL(url)
    const payload = JSON.stringify(body)
    const req = httpRequest(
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
  const json = await postJson(EMBED_URL, { model: EMBED_MODEL, input: inputs }, timeoutMs)
  const data: any[] = Array.isArray(json?.data) ? json.data : []
  if (data.length !== inputs.length) throw new Error(`embed count ${data.length} != ${inputs.length}`)
  return data
    .slice()
    .sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
    .map((d) => d.embedding as number[])
}

function cosine(a: number[], b: number[]): number {
  let dot = 0
  let na = 0
  let nb = 0
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0
}

function docText(s: SkillEntry): string {
  return `${s.id}\n${s.name}\n${s.desc}`
}

function loadVectors(skills: SkillEntry[]): Promise<number[][]> {
  const docs = skills.map(docText)
  const key = createHash("sha256").update(EMBED_MODEL + "\u0000" + docs.join("\u0000")).digest("hex")
  try {
    const cached = JSON.parse(readFileSync(CACHE, "utf-8"))
    if (cached?.key === key && Array.isArray(cached.vecs) && cached.vecs.length === docs.length) {
      return Promise.resolve(cached.vecs as number[][])
    }
  } catch {
    /* no cache yet */
  }
  return embed(docs, CATALOG_TIMEOUT_MS).then((vecs) => {
    try {
      mkdirSync(dirname(CACHE), { recursive: true })
      writeFileSync(CACHE, JSON.stringify({ key, vecs }))
    } catch {
      /* cache is optional */
    }
    return vecs
  })
}

// last query -> vector cache (same user message repeats on every tool step of a turn)
const queryCache = new Map<string, number[]>()

async function queryVector(text: string): Promise<number[]> {
  const key = text.slice(0, 2000)
  const hit = queryCache.get(key)
  if (hit) return hit
  const [vec] = await embed([key], QUERY_TIMEOUT_MS)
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

export default Plugin.define({
  id: "skill-router",
  async setup(ctx) {
    note("plugin setup (re)loaded")
    const registration = await ctx.session.hook("context", async (event: any) => {
      try {
        if (Date.now() < skipUntil) return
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
        const skills: SkillEntry[] = []
        const re = new RegExp(SKILL_RE.source, "g")
        let sm: RegExpExecArray | null
        while ((sm = re.exec(block))) {
          skills.push({ id: sm[1].trim(), name: sm[2].trim(), desc: sm[3].trim() })
        }
        if (skills.length <= TOP_K) return

        const query = lastUserText(event.messages)
        if (!query) return
        const qvec = await queryVector(query)
        const vecs = await loadVectors(skills)

        const scored = skills.map((s, i) => ({ s, score: cosine(qvec, vecs[i] ?? []) }))
        scored.sort((a, b) => b.score - a.score)
        const top = scored.slice(0, TOP_K)
        const rest = scored.slice(TOP_K)

        const head = block.slice(0, block.indexOf("<available_skills>") + "<available_skills>".length)
        const topXml = top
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
          `query="${query.replace(/\s+/g, " ").slice(0, 90)}" top=${top.map((t) => `${t.s.id}:${t.score.toFixed(2)}`).join(",")} block ${block.length}->${newBlock.length} chars`,
        )
      } catch (err) {
        skipUntil = Date.now() + FAIL_COOLDOWN_MS
        note(`hook failed (fail-open, cooldown ${Math.round(FAIL_COOLDOWN_MS / 1000)}s): ${err}`)
      }
    })
    return () => {
      void registration.dispose()
    }
  },
})
