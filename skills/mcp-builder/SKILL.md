---
name: mcp-builder
description: >
  Guide for designing, architecting, implementing, and testing production-quality Model Context
  Protocol (MCP) servers in Python (FastMCP) or TypeScript (@modelcontextprotocol/sdk). USE FOR:
  building MCP servers, designing MCP tools/resources/prompts, Streamable HTTP or stdio transports,
  and writing MCP evaluation suites.
license: Apache-2.0
metadata:
  category: developer
  source: anthropics/skills
  tags: mcp,fastmcp,typescript,python,tools,api
---

# MCP Server Builder Skill

Design and build clean, agent-ergonomic Model Context Protocol (MCP) servers that models use reliably on the first try.

## Phase 1: Agent-Centric Design
1. **Design Workflows, Not Raw REST Mirrors:** Group related low-level API calls into high-signal, task-oriented tools (e.g., `search_and_summarize_issues` rather than forcing 5 chained ID-lookup calls).
2. **Optimize Context Budget:** Return concise, structured Markdown or filtered JSON with pagination (`limit`, `cursor`, `has_more`, `total`) — never dump 50KB of noisy API boilerplate.
3. **Actionable Tool Descriptions & Schemas:**
   - Use clear verb-noun snake_case names (`github_list_pull_requests`, `db_query_readonly`).
   - Validate all inputs strictly with Pydantic v2 (Python) or Zod (TypeScript) including descriptions, bounds, enums, and sensible defaults.
   - Set MCP tool annotations accurately (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`).

## Phase 2: Clean Implementation
- **Python (`mcp.server.fastmcp` / `FastMCP`):** Use async handlers, `httpx.AsyncClient` with explicit timeouts, lifespan context for shared clients/pools, and structured error messages telling the agent *how to recover* (e.g., `"Invalid filter 'foo'; valid values: open, closed"`).
- **TypeScript (`@modelcontextprotocol/sdk`):** Use `McpServer`, Zod schemas, strict TypeScript types, and clean Streamable HTTP or `stdio` transport setup.
- **Security Hygiene:** Never log secrets, never print to `stdout` in `stdio` servers (always log to `stderr`), validate URLs/paths against SSRF & traversal, and enforce read-only defaults for destructive endpoints.

## Phase 3: Verification & Evaluation
- Verify tool discovery (`list_tools`), happy paths, invalid-input error recovery, pagination, and timeout handling with automated tests.
- Create 5–10 realistic end-to-end evaluation prompts covering multi-step tool chains and edge cases to verify the agent selects and chains your tools accurately.
