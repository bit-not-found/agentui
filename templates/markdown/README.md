# Markdown Reader Templates

Drop any `.json` file into this folder to add a new reading / publication template to the Local Markdown Reader (both Split View and Full-Page Studio). Templates reload live via `GET /api/templates`.

## Example Custom Template (`my-nordic-essay.json`)

```json
{
  "id": "nordic-essay",
  "name": "Nordic Essay",
  "tagline": "Minimalist Scandinavian monograph",
  "category": "editorial",
  "icon": "book",
  "accent": "#3b82f6",
  "paper_default": "light",
  "supports_paper_texture": true,
  "order": 70,
  "layout": {
    "header_style": "magazine_hero",
    "columns": 1,
    "drop_cap": true,
    "section_counters": false,
    "sidenotes": true,
    "ornamental_hr": "· · ·",
    "pull_quotes": true,
    "running_header": true,
    "chapter_breaks": false,
    "indent_paragraphs": false,
    "image_treatment": "magazine_hover"
  },
  "typography": {
    "font_family": "\"Georgia\", serif",
    "heading_font": "\"Inter\", sans-serif",
    "base_size_px": 17,
    "line_height": 1.85,
    "max_width_px": 700
  },
  "custom_css": ".reader-article-shell[data-template=\"nordic-essay\"] h2 { letter-spacing: 0.04em; text-transform: uppercase; }"
}
```

## Supported YAML Frontmatter Keys

Any Markdown document (archived webpages, dragged-and-dropped `.md` files, or new notes in Live Studio) can include YAML frontmatter to populate mastheads, title pages, running headers, and colophons automatically:

```yaml
---
title: "The Future of Local AI"
subtitle: "Designing calm, offline-first knowledge instruments"
author: "Ada Lovelace"
date: "2026-12-21"
issue_number: "No. 42 · Winter Edition"
category: "Essay"
abstract: "A concise summary rendered automatically in Academic Paper mode."
tags: [local-ai, typography, markdown]
---
```
