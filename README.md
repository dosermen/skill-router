# skill-router

English | [Русский](README.ru.md)

An OpenCode V2 plugin that routes the skill list at model dispatch time: instead of every available skill's full description sitting in the system prompt on every step, only the top-K skills most similar to the latest user message keep their full description; the rest are listed by id on one line and remain loadable with the `skill` tool.

![skill-router flow: user message → embed query → cosine vs cached catalog → top-5 full descriptions + id-only line](docs/skill-router.svg)

## Concrete gains (measured)

The `<available_skills>` block of a fresh 20-skill setup is **8 264 chars** — about **41 % of the assembled system prompt**. That whole block is re-sent on every model step. The router shrinks it to roughly **3 000 chars** per step, keeping the top-5 descriptions intact and all other skills listed by id.

| Latest user message | Skills kept in full (cosine) | Block before → after |
| --- | --- | --- |
| «сравни два прогона llama-bench: baseline и вариант» | bench-compare 0.80, bigrun 0.74, skill-creator 0.64, opencode 0.58, security-audit 0.56 | 8 264 → 3 055 chars |
| «поищи в интернете свежие новости про видеокарты» | web-search 0.52, research 0.49, opencode 0.42, find-skills 0.42, bench-compare 0.42 | 8 264 → 3 012 chars |
| «проверь безопасность этого кода на уязвимости» | security-audit 0.65, opencode 0.55, bench-compare 0.49, report 0.48, skill-creator 0.48 | 8 264 → 2 887 chars |
| «ставлю глобально» (live session, 21 skills) | research 0.56, skill-creator 0.55, writing-for-agents 0.53, find-skills 0.53, opencode 0.51 | 10 014 → 3 084 chars |

- **Per step:** about **−5 200 chars ≈ −1 300 tokens** (est. chars/4) — **−63 %** of the block, **−25 %** of the whole system prompt (char counts are exact, from `skill-router.log`).
- **Cost:** one embedding round-trip per new user message (~96 ms on a local CPU server; 0 ms on repeats inside the same turn, the query vector is cached by message text), plus a one-off catalog rebuild (~3 s) only when the skill set changes.
- **Scaling:** before grows linearly (~400 chars per skill: 40 skills ≈ 16 K chars), after stays ~top-5 + one id line (~2.8 K chars at 40 skills).
- **Routing quality:** the queries that need a skill put it first — benchmarking → `bench-compare`, web lookup → `web-search`, security review → `security-audit`.

What the rewrite looks like for the first row:

```text
<available_skills>
  <skill><id>bench-compare</id><name>bench-compare</name><description>… full …</description></skill>   (top-5, as-is)
  … 4 more full <skill> entries …
</available_skills>
Other available skills (id only - load by id with the skill tool if relevant): defuddle, diagnosing-bugs, find-skills, gh-cli, github-triage, log-analysis, modern-cpp, powershell-windows, report, research, vulkan-encyclopedia, web-search, writing-changelogs, writing-for-agents, writing-issues
```

## Evaluation (recall@K)

`eval/recall.ts` (Bun) measures how often a query's expected skill lands in the top-K, comparing embedding cosine, the BM25 fallback and a reciprocal-rank-fusion hybrid of the two. The catalog is the real 20-skill `<available_skills>` block dumped from a system prompt. Two query sets are included:

- `eval/queries.json` — 52 queries used while developing the fallback dictionary.
- `eval/queries-heldout.json` — 50 independently written queries, not used for tuning.

| Mode | Dev R@1 / R@3 / R@5 / MRR | Held-out R@1 / R@3 / R@5 / MRR |
| --- | --- | --- |
| embedding | 90.4 % / 98.1 % / 98.1 % / 0.933 | 74.0 % / 92.0 % / 96.0 % / 0.835 |
| bm25 (fallback) | 96.2 % / 100.0 % / 100.0 % / 0.978 | 70.0 % / 88.0 % / 96.0 % / 0.802 |
| hybrid (RRF) | 94.2 % / 98.1 % / 100.0 % / 0.966 | 80.0 % / 94.0 % / 94.0 % / 0.867 |

- BM25 numbers on the dev set are optimistic: the expansion dictionary was extended after looking at its misses there. On the held-out set BM25 matches embedding's R@5 (96 %) but is weaker on R@1 (70 % vs 74 %) — good enough as a fallback, not as the primary router.
- All three modes miss Russian paraphrases of `diagnosing-bugs` in the held-out set («почини падающий тест», «отладить падение в продакшене»): the descriptions are English and those verbs are not in the dictionary. That is why embedding stays the primary path.
- The RRF hybrid did not beat embedding on its own on these sets; the plugin keeps a hard switch (embedding when available, BM25 otherwise).
- Both sets are small and hand-written, so use these numbers as regression checks rather than a benchmark.

```bash
bun run eval/recall.ts <skills-block.txt> [eval/queries.json | eval/queries-heldout.json]
```

The input is any text containing the `<available_skills>…</available_skills>` block. Embedding vectors are cached in `eval/.embed-cache.json` (gitignored).

## How it works

OpenCode V2 plugins can register `ctx.session.hook("context", event)`, which runs before every agent-loop model request with the assembled `event.system` parts and `event.messages`.

1. The plugin finds the skills block in the system text: everything from `Skills provide specialized instructions and workflows for specific tasks.` through `</available_skills>`, parsed into `{id, name, description}` entries.
2. It takes the text of the latest user message, embeds it through an OpenAI-compatible `POST /v1/embeddings` endpoint and compares it (cosine) with the cached embeddings of all skill descriptions.
3. The block is rewritten to the same preamble plus the top-K full `<skill>` entries and one line:

   ```
   Other available skills (id only - load by id with the skill tool if relevant): defuddle, gh-cli, ...
   ```

4. The rewritten text is substituted into `event.system` for this request only; persisted history and configuration are untouched.

Lexical fallback: if the embedding endpoint is down, slow, or returns an error, the hook does **not** fall back to the full block. It logs the failure, skips embeddings for `FAIL_COOLDOWN_MS` (120 s) so a dead endpoint cannot add a timeout to every step, and ranks the same skills with BM25 (`k1=1.5`, `b=0.75`) over id, name and description:

- Unicode tokenization (Cyrillic + Latin), camelCase/PascalCase splitting (`VkGraphicsPipelineCreateInfo` → `vk`, `graphics`, `pipeline`, `create`, `info`), light stemming (`logs` → `log`, `ошибки` → `ошибк`) and a small Russian→English query-expansion dictionary (~90 stems: `безопасность` → `security`, `логи` → `log`, `скилл` → `skill`, …) because skill descriptions are mostly English while user messages are often Russian.
- If no query term matches any description, the prompt is left untouched (no arbitrary rewrite).

Fail-open: if the block/messages cannot be parsed at all, the prompt is left exactly as it was. After an unexpected hook error the hook pauses for `FAIL_COOLDOWN_MS`.

### Caching

- **Catalog vectors** are cached in `~/.cache/opencode/skill-router/cache.json`, keyed by `sha256(model + docs)`. A changed skill set rebuilds the cache once (a 20-description batch takes ~3 s on a local CPU embedding server).
- **Query vectors** are cached in memory by message text (up to 64): within one turn the same user message is re-sent on every tool step, so only the first step pays the embedding latency.

## Requirements

- OpenCode v2.x (tested on 2.4.3, V2 plugin API: `Plugin.define` + `ctx.session.hook("context", ...)`).
- Any HTTP(S) OpenAI-compatible embeddings endpoint. Tested with a llama.cpp `llama-server` running `Qwen3-Embedding-0.6B` (1024-d) at `http://127.0.0.1:5041/v1/embeddings` (local CPU server, ~96 ms/query).
- No other dependencies: the plugin uses only `node:fs`, `node:crypto`, `node:http`, `node:https`, `node:os`, `node:path`.

## Install

Copy `skill-router.ts` into the global plugins directory:

```text
~/.config/opencode/plugins/skill-router.ts
```

OpenCode discovers `.ts` files there automatically. A background CLI service (`opencode service`) caches plugin code, so after changing the file restart it; the desktop app picks the file up via its plugin watcher. The plugin is also testable per-run with `opencode run --standalone`, which uses a private server with a fresh plugin load.

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `SKILL_ROUTER_EMBED_URL` | `http://127.0.0.1:5041/v1/embeddings` | OpenAI-compatible embeddings endpoint (HTTP) |
| `SKILL_ROUTER_EMBED_MODEL` | `Qwen3-Embedding-0.6B` | Model name sent in the request body |
| `SKILL_ROUTER_TOP_K` | `5` | Upper bound on how many skills keep their full description (adaptive keep may return fewer) |
| `SKILL_ROUTER_HYBRID` | on | Set to `0` to rank by pure embedding cosine instead of the hybrid cosine+BM25 score (A/B) |
| `SKILL_ROUTER_HYBRID_W_COS` | `0.65` | Cosine weight in the hybrid score; BM25 takes the remainder |
| `SKILL_ROUTER_ADAPTIVE_TOPK` | on | Set to `0` to always keep exactly TOP_K descriptions instead of the adaptive count (A/B) |
| `SKILL_ROUTER_KEEP_RATIO` | `0.8` | Adaptive keep: a full description stays while its score >= top1 * ratio (always 1..TOP_K) |
| `SKILL_ROUTER_LOG` | `~/.cache/opencode/skill-router/skill-router.log` | Diagnostics log (one line per rewritten step) |
| `SKILL_ROUTER_CACHE` | `~/.cache/opencode/skill-router/cache.json` | Catalog vector cache |
| `SKILL_ROUTER_CACHE_BUST` | unset | Any changed value forces catalog and eval cache rebuilds when the endpoint model changes physically under the same URL/model name |
| `SKILL_ROUTER_DISABLE` | unset | Set to any non-empty value to disable the hook in this process (for A/B runs) |

Timeouts are constants in the file: query `12 s`, catalog `240 s`, failure cooldown `120 s`.

## Limits

- The endpoint should be fast: a new user message costs one embedding round-trip before the first model call (measured ~96 ms against Qwen3-Embedding-0.6B on a local CPU server; a GPU server or a cached repeat is faster).
- Routing is semantic, not lexical: a skill whose description does not match the wording of the request may drop out of the top-K; it is still listed by id, so the model can load it when it knows the id.
- The BM25 fallback only sees the description text and a fixed RU→EN dictionary; Russian paraphrases outside that dictionary fall back to id-only. See the evaluation section.
- The plugin matches the block by its English phrasing and the `<available_skills>`/`<skill>` XML shape of OpenCode 2.4.3. If OpenCode changes that rendering, the hook fails open (no rewrite) and the log line is the signal to update the parser.

## Companion plugin: tool-router.ts

`tool-router.ts` is a second, independent OpenCode plugin for the same idea applied to MCP tool schemas.

- On clearly coding/ops turns it switches `mem_*` / `mind_*` tool schemas to a "dormant" (lite) form: name + one-line purpose + required/enum params only (descriptions and optional tuning params dropped). Every tool stays callable; extra args still pass validation.
- On memory/MIND-ish queries (keyword trigger or embedding signal), short/ambiguous queries and embedding failures it keeps the full schemas (fail-open, 120 s cooldown).
- Always compacts the `<mcp_instructions>` block for the mem + mind + second-opinion servers when present (1358 -> 893 chars), even while embeddings are cooling down.

Measured (live standalone run): `-4212` chars of tool schemas + `-465` chars of MCP guidance = `-4677` chars (~1.2k tokens) per coding step, with zero lost tools.

Install it next to `skill-router.ts` (`~/.config/opencode/plugins/tool-router.ts`). It needs the same embeddings endpoint. Env: `TOOL_ROUTER_EMBED_URL`, `TOOL_ROUTER_EMBED_MODEL`, `TOOL_ROUTER_LOG` (default `~/.cache/opencode/tool-router/tool-router.log`), `TOOL_ROUTER_DISABLE` (kill switch for A/B). Rollback: delete the file.

## Measuring gains (stats.ts and live A/B)

`stats.ts` aggregates the two plugin logs into a savings summary:

```bash
bun run stats.ts [--since YYYY-MM-DD] [--json]
```

It sums the saved characters per step (skill block `A->B`, dormant tool schemas, MCP guidance) and prints estimated tokens as `chars / 4` (a rough proxy, not provider billing). Logs include local test runs, so treat absolute totals as diagnostics; check `--since` for a clean window.

Live A/B on the same task (standalone, `opencode-bridge/deepseek-v4.1-flash-free`, 3 steps, identical prompt):

| metric | plugins OFF | plugins ON | delta |
| --- | --- | --- | --- |
| step 1 input tokens | 9639 | 6917 | **-2722 (-28.2%)** |
| session input tokens | 10377 | 7347 | -3030 |
| session cache-read tokens | 26880 | 21760 | -5120 |
| output tokens | 289 | 333 | +44 (noise) |

Kill switches for A/B runs: `SKILL_ROUTER_DISABLE=1` and `TOOL_ROUTER_DISABLE=1` disable the respective hooks for that process.

## Rollback

Delete `~/.config/opencode/plugins/skill-router.ts`. The original system prompt is restored, nothing else was changed.

## License

MIT
