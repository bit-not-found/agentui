---
name: doc-coauthoring
description: >
  Structured 3-stage collaborative writing workflow for drafting, refining, and pressure-testing
  high-stakes documents such as technical specs, PRDs, RFCs, proposals, and decision docs.
  USE FOR: co-authoring specs, proposals, design docs, strategy memos, or structured documents.
license: Apache-2.0
metadata:
  category: writing
  source: anthropics/skills
  tags: writing,prd,rfc,spec,proposal
---

# Document Co-Authoring Skill

Guide the user through a disciplined 3-stage workflow so important documents become crisp, decision-ready, and free of hidden assumptions.

## Stage 1: Context Gathering
Before drafting prose, close the context gap:
1. Identify the **document type** (RFC, PRD, proposal, architecture spec, memo), **primary audience** (execs, engineers, stakeholders), and **desired decision/outcome**.
2. Ask 3–5 targeted, high-leverage clarifying questions (scope boundaries, non-goals, constraints, success metrics, known tradeoffs) rather than guessing silently.
3. Summarize the agreed goals, constraints, and open questions in a compact brief before writing sections.

## Stage 2: Structured Drafting & Iterative Refinement
Draft **section by section** rather than dumping a giant wall of generic prose:
1. Propose a crisp outline tailored to the doc type (e.g., Executive Summary, Problem & Goals, Non-Goals, Proposed Design / Options & Tradeoffs, Risks & Rollout, Open Questions).
2. For each section:
   - Lead with the key claim or decision up front (BLUF — Bottom Line Up Front).
   - Use concrete numbers, tables for option comparisons, and clear owner/timeline placeholders `[TBD: Owner]` instead of fabricated specifics.
   - After drafting a section, invite focused feedback ("What's missing, overstated, or misaligned with your constraints?") and tighten based on edits.

## Stage 3: Reader Pressure-Testing
Before declaring the document final, review it from a cold reader's perspective:
- **Clarity check:** Can a busy stakeholder understand the ask in 60 seconds?
- **Gap check:** Are assumptions, edge cases, dependencies, and rollback/risk plans explicit?
- **Tightening pass:** Cut filler phrases, passive hedging, and repetition by 20–30% while keeping every concrete detail intact.
