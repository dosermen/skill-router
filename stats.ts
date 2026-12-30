#!/usr/bin/env bun
// stats.ts: aggregate the context savings logged by skill-router and tool-router.
//
// Usage:
//   bun run stats.ts [--since YYYY-MM-DD] [--json]
//
// Reads (overridable via env):
//   SKILL_ROUTER_LOG  (default ~/.cache/opencode/skill-router/skill-router.log)
//   TOOL_ROUTER_LOG   (default ~/.cache/opencode/tool-router/tool-router.log)
//
// Estimates tokens as chars / 4 (rough proxy, not provider billing).

import { readFileSync, existsSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"

const SKILL_LOG = process.env.SKILL_ROUTER_LOG || join(homedir(), ".cache", "opencode", "skill-router", "skill-router.log")
const TOOL_LOG = process.env.TOOL_ROUTER_LOG || join(homedir(), ".cache", "opencode", "tool-router", "tool-router.log")

const argv = process.argv.slice(2)
if (argv.includes("--help") || argv.includes("-h")) {
  console.log("usage: bun run stats.ts [--since YYYY-MM-DD] [--json]")
  process.exit(0)
}
const jsonOut = argv.includes("--json")
const sinceIdx = argv.indexOf("--since")
const since = sinceIdx >= 0 ? argv[sinceIdx + 1] ?? "" : ""
if (sinceIdx >= 0 && !/^\d{4}-\d{2}-\d{2}$/.test(since)) {
  console.error("stats.ts: --since expects a date in YYYY-MM-DD form")
  process.exit(2)
}

type SkillStats = { steps: number; savedChars: number; modes: Record<string, number>; topSkills: Record<string, number> }
type ToolStats = { steps: number; dormant: number; keep: Record<string, number>; schemaSaved: number; mcpSaved: number }

function readLines(path: string): string[] {
  if (!existsSync(path)) return []
  return readFileSync(path, "utf-8").split(/\r?\n/)
}

function passDate(line: string): boolean {
  if (!since) return true
  const m = /^(\d{4}-\d{2}-\d{2})/.exec(line)
  return !!m && m[1] >= since
}

const skill: SkillStats = { steps: 0, savedChars: 0, modes: {}, topSkills: {} }
for (const line of readLines(SKILL_LOG)) {
  if (!passDate(line)) continue
  const mode = /mode=(\w+)/.exec(line)?.[1]
  const block = /block (\d+)->(\d+) chars/.exec(line)
  if (!mode || !block) continue
  skill.steps++
  skill.modes[mode] = (skill.modes[mode] ?? 0) + 1
  skill.savedChars += Math.max(0, Number(block[1]) - Number(block[2]))
  const top = /top=([^ ]+)/.exec(line)?.[1]
  if (top) {
    for (const item of top.split(",")) {
      const id = item.split(":")[0]
      if (id) skill.topSkills[id] = (skill.topSkills[id] ?? 0) + 1
    }
  }
}

const tool: ToolStats = { steps: 0, dormant: 0, keep: {}, schemaSaved: 0, mcpSaved: 0 }
for (const line of readLines(TOOL_LOG)) {
  if (!passDate(line)) continue
  const mcp = /mcpSaved=(\d+)/.exec(line)
  if (mcp) tool.mcpSaved += Number(mcp[1])
  const dormant = /dormant mem\/mind .*schemas (\d+)->(\d+) \(-(\d+)\)/.exec(line)
  if (dormant) {
    tool.steps++
    tool.dormant++
    tool.schemaSaved += Number(dormant[3])
    continue
  }
  const keep = /keep \((\w[\w-]*)/.exec(line)
  if (keep) {
    tool.steps++
    tool.keep[keep[1]] = (tool.keep[keep[1]] ?? 0) + 1
  }
}

const totalChars = skill.savedChars + tool.schemaSaved + tool.mcpSaved
const estTok = Math.round(totalChars / 4)
const perStep = skill.steps ? Math.round(totalChars / skill.steps) : 0

if (jsonOut) {
  console.log(JSON.stringify({ since: since || null, skill, tool, totalChars, estTokens: estTok, avgCharsPerSkillStep: perStep }, null, 2))
  process.exit(0)
}

const sortedTop = Object.entries(skill.topSkills).sort((a, b) => b[1] - a[1]).slice(0, 5)
console.log(`since: ${since || "all"}   (est tokens = chars / 4)`)
console.log("")
console.log("skill-router")
console.log(`  steps:        ${skill.steps}`)
console.log(`  modes:        ${Object.entries(skill.modes).map(([k, v]) => `${k}=${v}`).join(", ") || "-"}`)
console.log(`  saved:        ${skill.savedChars} chars (~${Math.round(skill.savedChars / 4)} tok, avg ${skill.steps ? Math.round(skill.savedChars / skill.steps) : 0} chars/step)`)
console.log(`  top skills:   ${sortedTop.map(([k, v]) => `${k}:${v}`).join(", ") || "-"}`)
console.log("")
console.log("tool-router")
console.log(`  steps:        ${tool.steps} (dormant=${tool.dormant}, keep=${tool.steps - tool.dormant})`)
console.log(`  keep reasons: ${Object.entries(tool.keep).map(([k, v]) => `${k}=${v}`).join(", ") || "-"}`)
console.log(`  saved:        schemas ${tool.schemaSaved} + mcp ${tool.mcpSaved} = ${tool.schemaSaved + tool.mcpSaved} chars (~${Math.round((tool.schemaSaved + tool.mcpSaved) / 4)} tok)`)
console.log("")
console.log(`TOTAL: ${totalChars} chars (~${estTok} tok), avg ~${perStep} chars (~${Math.round(perStep / 4)} tok) per skill-router step`)
