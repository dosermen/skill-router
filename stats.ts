#!/usr/bin/env bun
// stats.ts: aggregate the context savings logged by skill-router and tool-router.
//
// Usage:
//   bun run stats.ts [--since YYYY-MM-DD] [--json]        one-shot report
//   bun run stats.ts --serve [--port N] [--since ...]     live dashboard (auto-refresh 5s)
//
// Reads (overridable via env):
//   SKILL_ROUTER_LOG  (default ~/.cache/opencode/skill-router/skill-router.log)
//   TOOL_ROUTER_LOG   (default ~/.cache/opencode/tool-router/tool-router.log)
//   SKILL_ROUTER_STATS_PORT (default 5099)
//
// Estimates tokens as chars / 4 (rough proxy, not provider billing).

import { existsSync, readFileSync, statSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"

const SKILL_LOG = process.env.SKILL_ROUTER_LOG || join(homedir(), ".cache", "opencode", "skill-router", "skill-router.log")
const TOOL_LOG = process.env.TOOL_ROUTER_LOG || join(homedir(), ".cache", "opencode", "tool-router", "tool-router.log")

const argv = process.argv.slice(2)
if (argv.includes("--help") || argv.includes("-h")) {
  console.log("usage: bun run stats.ts [--since YYYY-MM-DD] [--json] | --serve [--port N]")
  process.exit(0)
}
const jsonOut = argv.includes("--json")
const serve = argv.includes("--serve")
const sinceIdx = argv.indexOf("--since")
const since = sinceIdx >= 0 ? argv[sinceIdx + 1] ?? "" : ""
if (sinceIdx >= 0 && !/^\d{4}-\d{2}-\d{2}$/.test(since)) {
  console.error("stats.ts: --since expects a date in YYYY-MM-DD form")
  process.exit(2)
}
const portIdx = argv.indexOf("--port")
const port = portIdx >= 0 ? Number(argv[portIdx + 1]) : Number(process.env.SKILL_ROUTER_STATS_PORT || 5099)
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  console.error("stats.ts: --port expects a valid port number")
  process.exit(2)
}

type SkillStats = { steps: number; savedChars: number; modes: Record<string, number>; topSkills: Record<string, number>; keepSum: number; keepN: number }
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

function tailLines(path: string, n: number): string[] {
  return readLines(path)
    .filter((l) => l.trim())
    .slice(-n)
}

function mtime(path: string): string | null {
  try {
    return statSync(path).mtime.toISOString()
  } catch {
    return null
  }
}

function buildStats() {
  const skill: SkillStats = { steps: 0, savedChars: 0, modes: {}, topSkills: {}, keepSum: 0, keepN: 0 }
  for (const line of readLines(SKILL_LOG)) {
    if (!passDate(line)) continue
    const mode = /mode=(\w+)/.exec(line)?.[1]
    const block = /block (\d+)->(\d+) chars/.exec(line)
    if (!mode || !block) continue
    skill.steps++
    skill.modes[mode] = (skill.modes[mode] ?? 0) + 1
    skill.savedChars += Math.max(0, Number(block[1]) - Number(block[2]))
    const keepK = /keepK=(\d+)\/(\d+)/.exec(line)
    if (keepK) {
      skill.keepSum += Number(keepK[1])
      skill.keepN++
    }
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
  const avgCharsPerSkillStep = skill.steps ? Math.round(skill.savedChars / skill.steps) : 0
  const avgCharsPerToolStep = tool.steps ? Math.round((tool.schemaSaved + tool.mcpSaved) / tool.steps) : 0
  return { since: since || null, skill, tool, totalChars, estTokens: estTok, avgCharsPerSkillStep, avgCharsPerToolStep }
}

// ---------------------------------------------------------------- live dashboard

const DASH_HTML = `<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>skill-router stats</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; }
  body { background:#0d1117; color:#c9d1d9; font:14px/1.45 ui-monospace,Consolas,monospace; margin:0; padding:20px; }
  h1 { font-size:17px; color:#e6edf3; margin:0 0 4px; }
  h2 { font-size:13px; color:#8b949e; text-transform:uppercase; letter-spacing:.08em; margin:22px 0 8px; }
  .sub { color:#8b949e; font-size:12px; margin-bottom:16px; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#3fb950; margin-right:6px; animation:blink 2s infinite; }
  @keyframes blink { 50% { opacity:.35; } }
  .cards { display:flex; flex-wrap:wrap; gap:10px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; min-width:150px; }
  .card .v { font-size:24px; font-weight:700; color:#e6edf3; }
  .card .k { font-size:11px; color:#8b949e; text-transform:uppercase; letter-spacing:.06em; }
  .badge { display:inline-block; background:#1f6feb33; color:#58a6ff; border:1px solid #1f6feb66; border-radius:10px; padding:1px 9px; font-size:12px; margin:0 6px 6px 0; }
  .bar-row { display:flex; align-items:center; gap:8px; margin:3px 0; }
  .bar-label { width:180px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; color:#c9d1d9; font-size:12px; }
  .bar-track { flex:1; background:#21262d; border-radius:4px; height:14px; position:relative; }
  .bar-fill { background:linear-gradient(90deg,#1f6feb,#3fb950); height:14px; border-radius:4px; }
  .bar-val { width:52px; text-align:right; color:#8b949e; font-size:12px; }
  pre { background:#010409; border:1px solid #30363d; border-radius:8px; padding:10px; font-size:11px; overflow-x:auto; max-height:220px; overflow-y:auto; white-space:pre-wrap; word-break:break-all; color:#8b949e; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width:900px) { .grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<h1><span class="dot"></span>skill-router stats</h1>
<div class="sub" id="sub">loading…</div>

<div class="cards" id="cards"></div>

<div class="grid">
  <div>
    <h2>skill-router</h2>
    <div id="modes"></div>
    <div id="topskills"></div>
  </div>
  <div>
    <h2>tool-router</h2>
    <div id="keep"></div>
    <div id="toolnums"></div>
  </div>
</div>

<div class="grid">
  <div><h2>skill-router.log (tail)</h2><pre id="tail-skill">…</pre></div>
  <div><h2>tool-router.log (tail)</h2><pre id="tail-tool">…</pre></div>
</div>

<script>
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, function (c) {
    return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
  });
}
function bars(el, rec, unit) {
  var entries = Object.entries(rec || {}).sort(function (a, b) { return b[1] - a[1]; }).slice(0, 8);
  if (!entries.length) { el.innerHTML = '<div class="sub">no data</div>'; return; }
  var max = entries[0][1] || 1;
  el.innerHTML = entries.map(function (e) {
    var pct = Math.round((e[1] / max) * 100);
    var label = escapeHtml(e[0]);
    return '<div class="bar-row"><div class="bar-label" title="' + label + '">' + label + '</div>' +
      '<div class="bar-track"><div class="bar-fill" style="width:' + pct + '%"></div></div>' +
      '<div class="bar-val">' + e[1] + (unit || '') + '</div></div>';
  }).join('');
}
function badges(el, rec) {
  var entries = Object.entries(rec || {});
  el.innerHTML = entries.length
    ? entries.map(function (e) { return '<span class="badge">' + escapeHtml(e[0]) + ': ' + e[1] + '</span>'; }).join('')
    : '<div class="sub">no data</div>';
}
function card(v, k) {
  return '<div class="card"><div class="v">' + v + '</div><div class="k">' + k + '</div></div>';
}
async function tick() {
  try {
    var r = await fetch('/api/stats');
    var d = await r.json();
    var s = d.skill, t = d.tool;
    document.getElementById('cards').innerHTML =
      card(d.totalChars.toLocaleString(), 'chars saved') +
      card('~' + d.estTokens.toLocaleString(), 'est tokens') +
      card(d.avgCharsPerSkillStep.toLocaleString(), 'avg chars/step') +
      card(s.steps, 'skill steps') +
      card(s.keepN ? (s.keepSum / s.keepN).toFixed(2) : '—', 'avg kept / TOP_K') +
      card(t.steps, 'tool steps');
    badges(document.getElementById('modes'), s.modes);
    bars(document.getElementById('topskills'), s.topSkills, '');
    bars(document.getElementById('keep'), t.keep, '');
    document.getElementById('toolnums').innerHTML =
      '<div class="sub">dormant: ' + t.dormant + ' &middot; schemas saved: ' + t.schemaSaved +
      ' chars &middot; mcp saved: ' + t.mcpSaved + ' chars</div>';
    document.getElementById('tail-skill').textContent = (d.tails.skill || []).join('\\n') || 'empty';
    document.getElementById('tail-tool').textContent = (d.tails.tool || []).join('\\n') || 'empty';
    var upd = d.mtimes.skill || d.mtimes.tool || '—';
    document.getElementById('sub').innerHTML =
      'since: <b>' + escapeHtml(d.since || 'all') + '</b> &middot; last log activity: ' + escapeHtml(upd) +
      ' &middot; auto-refresh 5s &middot; est = chars/4';
  } catch (e) {
    document.getElementById('sub').textContent = 'fetch failed: ' + e;
  }
}
setInterval(tick, 5000);
tick();
</script>
</body>
</html>`

if (serve) {
  Bun.serve({
    port,
    fetch(req) {
      const url = new URL(req.url)
      if (url.pathname === "/api/stats") {
        const stats = buildStats()
        return Response.json({
          ...stats,
          tails: { skill: tailLines(SKILL_LOG, 12), tool: tailLines(TOOL_LOG, 12) },
          mtimes: { skill: mtime(SKILL_LOG), tool: mtime(TOOL_LOG) },
        })
      }
      return new Response(DASH_HTML, { headers: { "Content-Type": "text/html; charset=utf-8" } })
    },
  })
  console.log(`stats dashboard: http://127.0.0.1:${port}  (since=${since || "all"}, auto-refresh 5s)`)
} else {
  const stats = buildStats()
  const { skill, tool, totalChars, estTokens: estTok, avgCharsPerSkillStep: perStep, avgCharsPerToolStep } = stats

  if (jsonOut) {
    console.log(JSON.stringify(stats, null, 2))
    process.exit(0)
  }

  const sortedTop = Object.entries(skill.topSkills).sort((a, b) => b[1] - a[1]).slice(0, 5)
  console.log(`since: ${since || "all"}   (est tokens = chars / 4)`)
  console.log("")
  console.log("skill-router")
  console.log(`  steps:        ${skill.steps}`)
  console.log(`  modes:        ${Object.entries(skill.modes).map(([k, v]) => `${k}=${v}`).join(", ") || "-"}`)
  console.log(`  saved:        ${skill.savedChars} chars (~${Math.round(skill.savedChars / 4)} tok, avg ${skill.steps ? Math.round(skill.savedChars / skill.steps) : 0} chars/step)`)
  console.log(`  kept:         ${skill.keepN ? `avg ${(skill.keepSum / skill.keepN).toFixed(2)} of TOP_K full descriptions (adaptive)` : "n/a (no keepK lines yet)"}`)
  console.log(`  avg/step:     ${perStep} chars (~${Math.round(perStep / 4)} tok)`)
  console.log(`  top skills:   ${sortedTop.map(([k, v]) => `${k}:${v}`).join(", ") || "-"}`)
  console.log("")
  console.log("tool-router")
  console.log(`  steps:        ${tool.steps} (dormant=${tool.dormant}, keep=${tool.steps - tool.dormant})`)
  console.log(`  keep reasons: ${Object.entries(tool.keep).map(([k, v]) => `${k}=${v}`).join(", ") || "-"}`)
  console.log(`  saved:        schemas ${tool.schemaSaved} + mcp ${tool.mcpSaved} = ${tool.schemaSaved + tool.mcpSaved} chars (~${Math.round((tool.schemaSaved + tool.mcpSaved) / 4)} tok)`)
  console.log(`  avg/step:     ${avgCharsPerToolStep} chars (~${Math.round(avgCharsPerToolStep / 4)} tok)`)
  console.log("")
  console.log(`TOTAL: ${totalChars} chars (~${estTok} tok), avg ~${perStep} chars (~${Math.round(perStep / 4)} tok) per skill-router step`)
}
