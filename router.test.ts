import { describe, expect, mock, test } from "bun:test"

mock.module("@opencode/plugin", () => ({
  Plugin: { define: (definition: unknown) => definition },
}))

const { adaptiveKeep, bm25Rank, cosine, fuseHybrid, refreshCatalog, tokenize } = await import("./skill-router")
const { liteTool, cos } = await import("./tool-router")

type SkillEntry = { id: string; name: string; desc: string }

const skills: SkillEntry[] = [
  { id: "security-audit", name: "security-audit", desc: "security vulnerability audit" },
  { id: "find-skills", name: "find-skills", desc: "find and search skills" },
]

describe("skill router", () => {
  test("tokenizes Russian text", () => {
    expect(tokenize("проверь безопасность").length).toBeGreaterThan(0)
  })

  test("BM25 ranks security skill for a security query", () => {
    const ranked = bm25Rank(skills, "проверь безопасность").sort((a, b) => b.score - a.score)
    expect(ranked[0].s.id).toBe("security-audit")
  })

  test("cosine rejects mismatched and non-finite vectors", () => {
    expect(cosine([1, 0], [1, 0])).toBe(1)
    expect(cosine([1, 0], [1])).toBe(0)
    expect(cosine([Number.NaN], [1])).toBe(0)
  })
})

describe("hybrid fusion", () => {
  test("lexical exact match lifts the right skill above a semantic twin", () => {
    // skill A slightly BEHIND B on cosine, but a clear BM25 winner
    const fused = fuseHybrid([0.6, 0.62], [5.0, 0.1], 0.65)
    expect(fused[0]).toBeGreaterThan(fused[1])
  })

  test("equal BM25 contributes nothing (bn=0, cosine-only ranking)", () => {
    const fused = fuseHybrid([0.4, 0.8], [3, 3], 0.65)
    expect(fused[0]).toBeCloseTo(0.65 * 0.4, 5)
    expect(fused[1]).toBeCloseTo(0.65 * 0.8, 5)
  })

  test("cosine is raw-clamped to [0,1], never stretched", () => {
    const fused = fuseHybrid([-0.5, 1.5], [0, 0], 0.65)
    expect(fused[0]).toBeCloseTo(0, 5)
    expect(fused[1]).toBeCloseTo(0.65, 5)
  })

  test("length mismatch falls back to pure cosine", () => {
    expect(fuseHybrid([0.5, 0.9], [1], 0.65)).toEqual([0.5, 0.9])
    expect(fuseHybrid([], [], 0.65)).toEqual([])
  })

  test("wCos=0 is pure BM25 order, wCos=1 is pure cosine order", () => {
    const bmOnly = fuseHybrid([0.9, 0.1], [1, 9], 0)
    expect(bmOnly[1]).toBeGreaterThan(bmOnly[0])
    const cosOnly = fuseHybrid([0.9, 0.1], [1, 9], 1)
    expect(cosOnly[0]).toBeGreaterThan(cosOnly[1])
  })
})

describe("adaptive keep", () => {
  test("flat top keeps everything (uncertain -> fail-open)", () => {
    expect(adaptiveKeep([0.62, 0.6, 0.6, 0.59, 0.58], 0.8)).toBe(5)
  })

  test("skewed top keeps only the clear winner", () => {
    expect(adaptiveKeep([0.9, 0.3, 0.28, 0.27, 0.26], 0.8)).toBe(1)
  })

  test("moderate split trims the tail", () => {
    // 0.68 * 0.8 = 0.544 -> keeps 0.68/0.61/0.58, drops 0.53/0.50
    expect(adaptiveKeep([0.68, 0.61, 0.58, 0.53, 0.5], 0.8)).toBe(3)
  })

  test("never keeps zero, non-positive top1 keeps all", () => {
    expect(adaptiveKeep([0.01], 0.8)).toBe(1)
    expect(adaptiveKeep([-0.2, -0.5], 0.8)).toBe(2)
    expect(adaptiveKeep([], 0.8)).toBe(0)
  })
})

describe("catalog refresh", () => {
  test("syncs an edited visible description into the catalog", () => {
    const catalog = [
      { id: "a", name: "a", desc: "old description" },
      { id: "b", name: "b", desc: "untouched" },
    ]
    const changed = refreshCatalog(catalog, [{ id: "a", name: "a", desc: "new description" }])
    expect(changed).toBe(true)
    expect(catalog[0].desc).toBe("new description")
    expect(catalog[1].desc).toBe("untouched")
  })

  test("syncs a renamed skill and ignores unknown ids", () => {
    const catalog = [{ id: "a", name: "old-name", desc: "d" }]
    const changed = refreshCatalog(catalog, [
      { id: "a", name: "new-name", desc: "d" },
      { id: "ghost", name: "ghost", desc: "not in catalog" },
    ])
    expect(changed).toBe(true)
    expect(catalog[0].name).toBe("new-name")
    expect(catalog.length).toBe(1)
  })

  test("no-op when nothing changed", () => {
    const catalog = [{ id: "a", name: "a", desc: "same" }]
    const changed = refreshCatalog(catalog, [{ id: "a", name: "a", desc: "same" }])
    expect(changed).toBe(false)
    expect(catalog[0].desc).toBe("same")
  })
})

describe("tool router", () => {
  test("lite schema keeps only existing required properties", () => {
    const tool = {
      description: "A tool with a detailed description.",
      input: {
        type: "object",
        additionalProperties: false,
        required: ["query", "missing"],
        properties: {
          query: { type: "string", minLength: 2, description: "Search query" },
          optional: { type: "boolean", description: "Optional flag" },
        },
      },
    }

    liteTool(tool)
    expect(tool.input.required).toEqual(["query"])
    // "optional" was dropped from a closed input: the flag must relax, otherwise a
    // call with {query, optional} (valid before the transform) would now fail validation
    expect(tool.input.additionalProperties).toBe(true)
    expect(tool.input.properties).toEqual({ query: { type: "string", minLength: 2 } })
  })

  test("closed input with nothing dropped keeps additionalProperties:false", () => {
    const tool = {
      description: "Every param is required or enum.",
      input: {
        type: "object",
        additionalProperties: false,
        required: ["mode"],
        properties: {
          mode: { type: "string", enum: ["a", "b"] },
        },
      },
    }

    liteTool(tool)
    expect(tool.input.properties).toEqual({ mode: { type: "string", enum: ["a", "b"] } })
    expect(tool.input.additionalProperties).toBe(false)
  })

  test("open input: dropping optional properties does not add additionalProperties", () => {
    const tool = {
      description: "Open object.",
      input: {
        type: "object",
        required: ["query"],
        properties: {
          query: { type: "string" },
          optional: { type: "boolean" },
        },
      },
    }

    liteTool(tool)
    expect(tool.input.properties).toEqual({ query: { type: "string" } })
    expect(tool.input.additionalProperties).toBeUndefined()
  })

  test("restrictive additionalProperties schema relaxes when properties are dropped", () => {
    const tool = {
      description: "Closed with a schema-typed additionalProperties.",
      input: {
        type: "object",
        additionalProperties: { type: "string" },
        required: ["query"],
        properties: {
          query: { type: "string" },
          optional: { type: "number" },
        },
      },
    }

    liteTool(tool)
    // optional (number) would be checked against {type:string} after the drop
    expect(tool.input.additionalProperties).toBe(true)
  })

  test("lite schema removes docs and retains structural unions and patterns", () => {
    const tool = {
      description: "A tool with documentation.",
      input: {
        type: "object",
        title: "Tool input",
        examples: [{ query: "example" }],
        $schema: "https://json-schema.org/draft/2020-12/schema",
        $comment: "documentation",
        required: ["query"],
        properties: {
          query: {
            title: "Query",
            description: "Search query",
            anyOf: [{ type: "string", pattern: "^[a-z]+$" }, { type: "number" }],
          },
        },
      },
    }

    liteTool(tool)
    expect(tool.input.description).toBeUndefined()
    expect(tool.input.title).toBeUndefined()
    expect(tool.input.examples).toBeUndefined()
    expect(tool.input.$schema).toBeUndefined()
    expect(tool.input.$comment).toBeUndefined()
    expect(tool.input.properties.query).toEqual({
      anyOf: [{ type: "string", pattern: "^[a-z]+$" }, { type: "number" }],
    })
  })

  test("cos rejects mismatched dimensions", () => {
    expect(cos([1, 0], [1, 0])).toBe(1)
    expect(cos([1, 0], [1])).toBe(0)
  })
})
