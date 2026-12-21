---
name: frontend-design
description: >
  Create distinctive, production-grade frontend interfaces, web pages, and UI components with high
  aesthetic craft and zero generic AI slop. USE FOR: designing or coding landing pages, dashboards,
  web apps, React/HTML/CSS components, layouts, animations, and UI redesigns.
license: Apache-2.0
metadata:
  category: design
  source: anthropics/skills
  tags: ui,css,html,react,design-system
---

# Frontend Design Skill

Build bold, memorable, production-grade web interfaces that feel intentionally art-directed rather than generic template output.

## Step 1: Establish an Intentional Aesthetic Direction
Before writing code, commit to a clear design thesis tailored to the product's context:
- **Purpose & Audience:** Who uses this interface and what is the primary action?
- **Visual Tone:** Pick one strong direction (e.g., editorial minimalism, tactile industrial dark, crisp Swiss grid, warm magazine, brutalist utility, refined glass) and execute it cohesively.
- **Signature Detail:** Define 1–2 memorable craft details (e.g., expressive display typography, crisp hairline borders, subtle grid texture, purposeful staggered reveal).

## Step 2: Enforce Visual Craft Standards
- **Typography:** Pair a distinctive display/heading font with a clean, highly readable body font and crisp monospace for data/metrics. Avoid default generic stacks (`Inter`/`Arial`-only blandness) when expressive typography fits. Establish a clear scale with tight heading tracking and generous body line-height (`1.5–1.65`).
- **Color & Surface Hierarchy:** Define semantic CSS custom properties (`--bg`, `--surface`, `--surface-elevated`, `--border`, `--text`, `--muted`, `--accent`). Use ONE dominant surface palette with ONE decisive accent color — avoid clichéd purple-blue rainbow gradients on white backgrounds. Verify >= 4.5:1 contrast for body text.
- **Spatial Composition:** Use deliberate spacing rhythms, generous negative space, crisp alignment, and asymmetric or magazine-inspired grids where appropriate. Never crowd cards with redundant borders, shadows, and badges all at once.
- **Motion & Interaction:** Focus animation on high-leverage moments (initial staggered entrance, crisp hover/focus micro-interactions, smooth dialog/drawer transitions) using `transform`/`opacity` and respecting `prefers-reduced-motion`.

## Step 3: Deliver Complete, Accessible Code
- Use semantic HTML (`<header>`, `<nav>`, `<main>`, `<section>`, `<dialog>`, `<button>`), visible `:focus-visible` rings, keyboard navigation, and responsive mobile breakpoints (`@media` / container queries).
- Provide complete, runnable code with cohesive styling — no placeholder `/* add styles here */` stubs.
