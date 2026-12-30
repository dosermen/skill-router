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
- **Cost:** one embedding round-trip per new user message (~0.6–1 s on the phone endpoint used for testing; 0 ms on repeats inside the same turn, the query vector is cached by message text), plus a one-off catalog rebuild (~9–70 s) only when the skill set changes.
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

## How it works

OpenCode V2 plugins can register `ctx.session.hook("context", event)`, which runs before every agent-loop model request with the assembled `event.system` parts and `event.messages`.

1. The plugin finds the skills block in the system text: everything from `Skills provide specialized instructions and workflows for specific tasks.` through `</available_skills>`, parsed into `{id, name, description}` entries.
2. It takes the text of the latest user message, embeds it through an OpenAI-compatible `POST /v1/embeddings` endpoint and compares it (cosine) with the cached embeddings of all skill descriptions.
3. The block is rewritten to the same preamble plus the top-K full `<skill>` entries and one line:

   ```
   Other available skills (id only - load by id with the skill tool if relevant): defuddle, gh-cli, ...
   ```

4. The rewritten text is substituted into `event.system` for this request only; persisted history and configuration are untouched.

Fail-open: if the endpoint is down, slow, or the block/messages cannot be parsed, the prompt is left exactly as it was. After a failure the router backs off for `FAIL_COOLDOWN_MS` (120 s) so a dead endpoint cannot add a timeout to every step.

### Caching

- **Catalog vectors** are cached in `~/.cache/opencode/skill-router/cache.json`, keyed by `sha256(model + docs)`. A changed skill set rebuilds the cache once (a 20-description batch takes ~9–70 s on a phone-class embedding server).
- **Query vectors** are cached in memory by message text (up to 64): within one turn the same user message is re-sent on every tool step, so only the first step pays the embedding latency.

## Requirements

- OpenCode v2.x (tested on 2.4.3, V2 plugin API: `Plugin.define` + `ctx.session.hook("context", ...)`).
- Any OpenAI-compatible embeddings endpoint. Tested with a llama.cpp `llama-server` running `Qwen3-Embedding-0.6B` (1024-d) at `http://127.0.0.1:5031/v1/embeddings` (reached over `adb forward` from a phone).
- No other dependencies: the plugin uses only `node:fs`, `node:crypto`, `node:http`, `node:os`, `node:path`.

## Install

Copy `skill-router.ts` into the global plugins directory:

```text
~/.config/opencode/plugins/skill-router.ts
```

OpenCode discovers `.ts` files there automatically. A background CLI service (`opencode service`) caches plugin code, so after changing the file restart it; the desktop app picks the file up via its plugin watcher. The plugin is also testable per-run with `opencode run --standalone`, which uses a private server with a fresh plugin load.

## Configuration (environment variables)

| Variable | Default | Meaning |
| --- | --- | --- |
| `SKILL_ROUTER_EMBED_URL` | `http://127.0.0.1:5031/v1/embeddings` | OpenAI-compatible embeddings endpoint (HTTP) |
| `SKILL_ROUTER_EMBED_MODEL` | `Qwen3-Embedding-0.6B` | Model name sent in the request body |
| `SKILL_ROUTER_TOP_K` | `5` | Number of skills that keep their full description |
| `SKILL_ROUTER_LOG` | `~/.cache/opencode/skill-router/skill-router.log` | Diagnostics log (one line per rewritten step) |
| `SKILL_ROUTER_CACHE` | `~/.cache/opencode/skill-router/cache.json` | Catalog vector cache |

Timeouts are constants in the file: query `12 s`, catalog `240 s`, failure cooldown `120 s`.

## Limits

- The endpoint should be fast: a new user message costs one embedding round-trip before the first model call (measured ~0.6–1 s against Qwen3-Embedding-0.6B on a phone; a local GPU/CPU server is faster).
- Routing is semantic, not lexical: a skill whose description does not match the wording of the request may drop out of the top-K; it is still listed by id, so the model can load it when it knows the id.
- The plugin matches the block by its English phrasing and the `<available_skills>`/`<skill>` XML shape of OpenCode 2.4.3. If OpenCode changes that rendering, the hook fails open (no rewrite) and the log line is the signal to update the parser.

## Rollback

Delete `~/.config/opencode/plugins/skill-router.ts`. The original system prompt is restored, nothing else was changed.

## License

MIT
