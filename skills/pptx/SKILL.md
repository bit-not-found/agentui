---
name: pptx
description: >
  Design, build, edit, and polish presentation slide decks (.pptx) with strong visual hierarchy,
  concise storytelling, varied slide layouts, charts, and python-pptx automation. USE FOR:
  creating pitch decks, presentations, slide outlines, keynote decks, or editing .pptx files.
license: Apache-2.0
allowed-tools: generate_pptx_file export_document read_file
metadata:
  category: document
  source: anthropics/skills
  tags: pptx,slides,powerpoint,presentations,python-pptx
---

# Presentation & Slide Deck (`.pptx`) Skill

Create executive-ready slide decks where every slide communicates ONE clear takeaway visually instead of dumping dense paragraphs.

## Step 1: Storyline & Slide Architecture
- **One Idea Per Slide:** Every slide title should be an **action title** stating the insight (e.g., *"Q4 Retention Jumped 14% After Onboarding Redesign"*), not a generic label (*"Retention"*).
- **Tight Text Budget:** Aim for <= 50–70 words per content slide, 3–5 crisp bullets max, and >= 30% clean whitespace.
- **Vary Layouts Across Consecutive Slides:** Alternate between Hero Title, 2-Column Comparison, Big KPI Callout Row, Timeline/Process Flow, Visual/Chart + Takeaway, and Clean Summary — never repeat 8 identical bullet slides in a row.

## Step 2: Visual Design & `python-pptx` Execution
- Use widescreen `16:9` (`13.333 in x 7.5 in`), one cohesive palette (1 background, 1 dark/light text, 1 dominant brand color, 1 muted accent), and legible typography (`28–36 pt` titles, `15–18 pt` body, `>= 12 pt` captions).
- Keep explicit safe margins (`0.6 in` left/right, `0.5 in` top/bottom) and compute exact bounding boxes so shapes and text frames NEVER overlap or overflow.
- Use native PowerPoint charts/tables (`slide.shapes.add_chart`, `add_table`) rather than ASCII art or pasted blurry text.

## Step 3: Visual QA
- Verify slide count, text fit, and contrast; if LibreOffice + `pdftoppm` are available, render slides to PNG to inspect alignment, wrapping, and spacing visually.
