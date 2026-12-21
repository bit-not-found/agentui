---
name: brand-guidelines
description: >
  Apply consistent brand identity rules — typography, color hierarchy, tone of voice, layout
  guardrails, and visual styling — across documents, decks, web pages, and marketing assets.
  USE FOR: brand consistency checks, styling assets to brand guidelines, creating a brand kit,
  or aligning copy and visuals to a company identity.
license: Apache-2.0
metadata:
  category: design
  source: anthropics/skills
  tags: branding,style-guide,visual-identity,typography
---

# Brand Guidelines Skill

Keep every visual, typographic, and editorial deliverable strictly aligned to a cohesive brand system.

## Step 1: Establish or Extract Brand Tokens
If the user supplies brand colors, fonts, or voice rules, lock onto them verbatim. Otherwise, propose a concise **Brand System Card** upfront before applying it:
- **Primary & Secondary Palette:** Dominant canvas color, primary brand accent (<= 15% of visual area), neutral text/border scale, and forbidden clashes.
- **Typography Rules:** Display/heading typeface, body typeface, weight rules, casing rules, and minimum readable sizes.
- **Voice & Tone:** 3 concrete attributes (e.g., *Direct, Grounded, Technical* — not vague buzzwords) with "Do / Don't" phrasing examples.

## Step 2: Apply Across Deliverables
- **Web / UI:** Enforce CSS custom properties from the brand palette; keep button hierarchy (primary / secondary / ghost) consistent across every screen.
- **Slides & Docs:** Match heading colors, callout borders, table header fills, and chart series colors strictly to the brand palette.
- **Audit Mode:** When reviewing an existing asset, report specific concrete mismatches (contrast, off-brand hues, inconsistent heading hierarchy, off-tone copy) with exact replacements.
