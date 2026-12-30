import { describe, expect, mock, test } from "bun:test"

mock.module("@opencode/plugin", () => ({
  Plugin: { define: (definition: unknown) => definition },
}))

const { bm25Rank, cosine, tokenize } = await import("./skill-router")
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

describe("tool router", () => {
  test("lite schema keeps only existing required properties", () => {
    const tool = {
      description: "A tool with a detailed description.",
      input: {
        type: "object",
        required: ["query", "missing"],
        properties: {
          query: { type: "string", description: "Search query" },
          optional: { type: "boolean", description: "Optional flag" },
        },
      },
    }

    liteTool(tool)
    expect(tool.input.required).toEqual(["query"])
    expect(tool.input.properties).toEqual({ query: { type: "string" } })
  })

  test("cos rejects mismatched dimensions", () => {
    expect(cos([1, 0], [1, 0])).toBe(1)
    expect(cos([1, 0], [1])).toBe(0)
  })
})
