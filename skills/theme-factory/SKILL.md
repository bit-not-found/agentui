---
name: theme-factory
description: >
  Design and generate cohesive color palettes, typography pairings, dark/light surface tokens,
  and CSS/JSON UI themes for apps, websites, slides, and documents. USE FOR: creating UI themes,
  color systems, dark mode palettes, CSS design tokens, or restyling interfaces.
license: Apache-2.0
metadata:
  category: design
  source: anthropics/skills
  tags: themes,colors,design-tokens,css,typography
---

# Theme Factory Skill

Generate cohesive, accessible, ready-to-paste theme systems with complete semantic tokens.

## Theme Architecture
Every theme must define a balanced, contrast-verified token set rather than random hex codes:
1. **Surface Ladder (3–4 steps):** `--bg` (canvas), `--surface` (panels/cards), `--surface-elevated` (modals/menus), `--surface-hover`, plus subtle hairline `--border` and `--border-strong`.
2. **Text Hierarchy (3 steps):** `--text` (primary >= 7:1 contrast), `--text-soft` (secondary >= 4.5:1), `--text-muted` (labels/metadata >= 4.5:1).
3. **Brand & Semantic Accents:** `--accent`, `--accent-hover`, `--accent-subtle` (translucent tint), plus harmonious `--ok`, `--warn`, and `--danger` tokens tuned to the same saturation/luminance family.
4. **Typography & Geometry:** Paired Display + UI Sans + Monospace font stacks, border-radius scale (`--radius-sm/md/lg`), and subtle elevation shadows.

## Delivery Format
- Output ready-to-drop CSS `:root { ... }` (and dark/light variants when requested) plus a concise visual token table showing exact hex values, roles, and contrast rationale.
- Ensure every theme feels intentional and distinct (e.g., *Nordic Slate*, *Warm Editorial Paper*, *Obsidian Copper*, *Forest Botanical*, *Midnight Ocean*) — never generic muddy gray.
