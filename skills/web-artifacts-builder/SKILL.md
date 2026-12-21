---
name: web-artifacts-builder
description: >
  Build rich, standalone, interactive single-file HTML/CSS/JS web artifacts — calculators,
  visualizers, dashboards, interactive explainers, games, and micro-tools — that run immediately
  in any browser with zero build step. USE FOR: building interactive web artifacts, standalone
  HTML widgets, live calculators, interactive demos, or browser mini-apps.
license: Apache-2.0
metadata:
  category: developer
  source: anthropics/skills
  tags: html,artifacts,interactive,widgets,webapp
---

# Web Artifacts Builder Skill

Build polished, self-contained interactive web apps and visual tools that work immediately out of the box.

## Engineering & UX Standards
1. **Zero-Dependency Self-Contained Delivery:** Produce a single clean HTML file (inline semantic CSS + vanilla ES2022 JS, or pinned lightweight ESM/CDN only if truly needed) with zero broken imports, zero console errors, and instant startup.
2. **Real Interactivity & Live Feedback:**
   - Wire every control (sliders, filters, tabs, search inputs, reset/export buttons) to live reactive state updates with smooth visual feedback.
   - Include realistic sample/default data preloaded on initial render so the artifact looks alive immediately instead of an empty blank screen.
3. **Visual Polish & Accessibility:**
   - Use modern CSS custom properties, responsive CSS Grid/Flexbox layouts, clean dark/light contrast, keyboard navigation, and accessible `aria-label` / `<label>` semantics.
   - Sanitize any dynamic user text with `textContent` / escaping (never unsafe raw `innerHTML` on untrusted strings).
4. **Completeness:** Always deliver complete, runnable code with clear structure — never omit core functions with `// TODO` placeholders.
