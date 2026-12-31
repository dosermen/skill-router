// Integration tests for the "context" hook body (runHook) against a synthetic
// event: a mock embeddings endpoint (Bun.serve) provides deterministic vectors
// so hybrid ranking, adaptive keep and every kill switch are assertable.
import { afterAll, beforeEach, describe, expect, mock, test } from "bun:test"
import { mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { join } from "node:path"

mock.module("@opencode/plugin", () => ({
  Plugin: { define: (definition: unknown) => definition },
}))

const { runHook, __resetStateForTests } = await import("./skill-router")

// --- deterministic mock embeddings endpoint --------------------------------
// One dimension per vocabulary word; a vector marks which words occur in text.
const VOCAB = ["security", "search", "code", "test", "deploy", "doc", "data"]
function vec(text: string): number[] {
  const t = text.toLowerCase()
  return VOCAB.map((w) => (t.includes(w) ? 1 : 0))
}

let failEmbed = false
const server = Bun.serve({
  port: 0,
  async fetch(req) {
    if (failEmbed) return new Response("embed down", { status: 500 })
    const url = new URL(req.url)
    if (url.pathname !== "/v1/embeddings") return new Response("not found", { status: 404 })
    const body = (await req.json()) as { input?: unknown }
    const inputs = Array.isArray(body.input) ? (body.input as string[]) : []
    return Response.json({
      data: inputs.map((text, index) => ({ index, embedding: vec(String(text)) })),
    })
  },
})

// --- fixtures --------------------------------------------------------------
type Skill = { id: string; desc: string }

// 7 visible skills (> TOP_K=5), each owning exactly one VOCAB dimension.
const SKILLS: Skill[] = [
  { id: "security-audit", desc: "security vulnerability audit" },
  { id: "find-skills", desc: "find and search skills" },
  { id: "code-review", desc: "review code quality" },
  { id: "test-runner", desc: "run unit tests" },
  { id: "deploy-notes", desc: "deploy release notes" },
  { id: "doc-writer", desc: "write documentation" },
  { id: "data-etl", desc: "data pipeline etl" },
]
const REST_IDS = ["extra-one", "extra-two"]

function systemText(skills: Skill[] = SKILLS): string {
  const xml = skills
    .map((s) => `  <skill>\n    <id>${s.id}</id>\n    <name>${s.id}</name>\n    <description>${s.desc}</description>\n  </skill>`)
    .join("\n")
  return [
    "You are an agent.",
    "Skills provide specialized instructions and workflows for specific tasks.",
    "",
    "<available_skills>",
    xml,
    "</available_skills>",
    `Other available skills (id only - load by id with the skill tool if relevant): ${REST_IDS.join(", ")}`,
    "End of system prompt.",
  ].join("\n")
}

function makeEvent(system: string, query: string) {
  return {
    system: [{ type: "text", text: system }],
    messages: [{ role: "user", content: query }],
  }
}

// --- env / state plumbing --------------------------------------------------
const TMP = join("C:\\Users\\000\\AppData\\Local\\Temp\\opencode", "skill-router-hook-test")
mkdirSync(TMP, { recursive: true })
const LOG = join(TMP, "hook.log")
const CACHE = join(TMP, "cache.json")

const ENV_KEYS = [
  "SKILL_ROUTER_EMBED_URL",
  "SKILL_ROUTER_LOG",
  "SKILL_ROUTER_CACHE",
  "SKILL_ROUTER_DISABLE",
  "SKILL_ROUTER_HYBRID",
  "SKILL_ROUTER_ADAPTIVE_TOPK",
  "SKILL_ROUTER_TOP_K",
  "SKILL_ROUTER_KEEP_RATIO",
  "SKILL_ROUTER_HYBRID_W_COS",
] as const
const savedEnv = new Map<string, string | undefined>(ENV_KEYS.map((k) => [k, process.env[k]]))
const VOLATILE_KEYS = ENV_KEYS.filter((k) => k !== "SKILL_ROUTER_EMBED_URL" && k !== "SKILL_ROUTER_LOG" && k !== "SKILL_ROUTER_CACHE")

beforeEach(() => {
  process.env.SKILL_ROUTER_EMBED_URL = `http://127.0.0.1:${server.port}/v1/embeddings`
  process.env.SKILL_ROUTER_LOG = LOG
  process.env.SKILL_ROUTER_CACHE = CACHE
  for (const k of VOLATILE_KEYS) delete process.env[k]
  failEmbed = false
  writeFileSync(LOG, "")
  __resetStateForTests()
})

afterAll(() => {
  server.stop(true)
  for (const [k, v] of savedEnv) {
    if (v === undefined) delete process.env[k]
    else process.env[k] = v
  }
})

const logText = () => readFileSync(LOG, "utf-8")

describe("skill-router hook integration", () => {
  test("hybrid rewrite: winner keeps the full description, the rest collapse to an id line", async () => {
    const original = systemText()
    const event = makeEvent(original, "security audit")
    await runHook(event)
    const out = event.system[0].text

    expect(out).not.toBe(original)
    expect(out).toContain("<id>security-audit</id>")
    expect(out).toContain("<description>security vulnerability audit</description>")
    // only the winner keeps a full <skill> block
    expect(out).not.toContain("<id>find-skills</id>")
    expect(out).toContain(
      "Other available skills (id only - load by id with the skill tool if relevant): find-skills, code-review",
    )

    const log = logText()
    expect(log).toContain("mode=hybrid")
    expect(log).toContain("keepK=1/5")
  })

  test("flat top (no evidence anywhere) fails open: all TOP_K descriptions stay", async () => {
    const event = makeEvent(systemText(), "xyzzy plugh")
    await runHook(event)
    const out = event.system[0].text

    expect(out).toContain("<id>deploy-notes</id>")
    expect(out).not.toContain("<id>data-etl</id>")

    const log = logText()
    expect(log).toContain("mode=hybrid")
    expect(log).toContain("keepK=5/5")
  })

  test("SKILL_ROUTER_ADAPTIVE_TOPK=0 keeps exactly TOP_K even for a skewed top", async () => {
    process.env.SKILL_ROUTER_ADAPTIVE_TOPK = "0"
    const event = makeEvent(systemText(), "security audit")
    await runHook(event)
    const out = event.system[0].text

    expect(logText()).toContain("keepK=5/5")
    // 5th-ranked skill still gets a full block, 6th does not
    expect(out).toContain("<id>deploy-notes</id>")
    expect(out).not.toContain("<id>doc-writer</id>")
  })

  test("SKILL_ROUTER_HYBRID=0 ranks by pure cosine (mode=embedding)", async () => {
    process.env.SKILL_ROUTER_HYBRID = "0"
    const event = makeEvent(systemText(), "security audit")
    await runHook(event)

    const log = logText()
    expect(log).toContain("mode=embedding")
    expect(log).not.toContain("mode=hybrid")
    expect(log).toContain("keepK=1/5")
    expect(event.system[0].text).toContain("<description>security vulnerability audit</description>")
  })

  test("embed endpoint down: BM25 fallback still rewrites (mode=bm25)", async () => {
    failEmbed = true
    const event = makeEvent(systemText(), "security audit")
    await runHook(event)

    const log = logText()
    expect(log).toContain("embed failed -> BM25 fallback")
    expect(log).toContain("mode=bm25")
    expect(event.system[0].text).toContain("<description>security vulnerability audit</description>")
  })

  test("embed down + no lexical match: prompt left untouched (fail-open)", async () => {
    failEmbed = true
    const event = makeEvent(systemText(), "xyzzy plugh")
    const before = event.system[0].text
    await runHook(event)

    expect(event.system[0].text).toBe(before)
    expect(logText()).toContain("no lexical match")
  })

  test("SKILL_ROUTER_DISABLE kill switch: prompt untouched, nothing logged", async () => {
    process.env.SKILL_ROUTER_DISABLE = "1"
    const event = makeEvent(systemText(), "security audit")
    const before = event.system[0].text
    await runHook(event)

    expect(event.system[0].text).toBe(before)
    expect(logText()).toBe("")
  })

  test("live catalog refresh: edited description is re-synced and rest ids return", async () => {
    const first = makeEvent(systemText(), "security audit")
    await runHook(first)
    expect(logText()).not.toContain("catalog refreshed")

    const edited = SKILLS.map((s) =>
      s.id === "security-audit" ? { ...s, desc: "incident response playbook" } : s,
    )
    const second = makeEvent(systemText(edited), "incident response playbook")
    await runHook(second)
    const out = second.system[0].text
    const log = logText()

    expect(log).toContain("catalog refreshed")
    expect(out).toContain("<description>incident response playbook</description>")
    expect(out).not.toContain("<description>security vulnerability audit</description>")
    // ranking now runs over the full catalog (9 entries incl. rest ids)
    expect(out).toContain("extra-one")
  })
})
