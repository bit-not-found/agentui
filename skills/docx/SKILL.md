---
name: docx
description: >
  Create, read, edit, format, and review Microsoft Word documents (.docx) including structured
  headings, tables, headers/footers, styles, comments, and tracked changes using python-docx or
  OOXML workflows. USE FOR: generating Word docs, editing .docx files, reports, contracts, resumes,
  and formatted document exports.
license: Apache-2.0
allowed-tools: generate_word_doc export_document read_file
metadata:
  category: document
  source: anthropics/skills
  tags: docx,word,documents,python-docx,ooxml
---

# Word Document (`.docx`) Skill

Design and generate clean, publication-ready `.docx` files with consistent typography, semantic styles, and zero broken XML.

## Core Workflow
1. **Plan Document Structure:** Outline title block, heading hierarchy (`Heading 1`–`Heading 3`), executive summary, tables, callouts, and page breaks before writing code.
2. **Use Proper Word Styles (Never Hack Spacing):**
   - Apply built-in/custom paragraph styles (`Title`, `Heading 1`, `Heading 2`, `Normal`) instead of manual bold + empty newline hacks so Word's Navigation Pane and Table of Contents work automatically.
   - Set consistent margins (`1 in` / `0.75 in`), clean sans-serif or serif body font (`10.5–11 pt`), generous line spacing (`1.15`), and explicit `space_before` / `space_after`.
3. **Tables & Lists:**
   - Style tables with subtle header shading, explicit column widths, cell padding, repeating header rows (`w:tblHeader`), and `cantSplit` on rows so rows never tear awkwardly across page breaks.
   - Use true Word bullet/numbered lists rather than literal `"- "` text prefixes.
4. **Editing Existing `.docx` Files:**
   - When modifying existing documents, preserve existing styles, headers/footers, and numbering; use OOXML tracked-changes (`w:ins` / `w:del`) when redlining or reviewing legal/business drafts.
5. **Verify Output:** Always validate by opening/extracting text with `python-docx` (or rendering to PDF/images with LibreOffice + `pdftoppm` when available) to confirm zero clipping, orphan headings, or malformed tables.
