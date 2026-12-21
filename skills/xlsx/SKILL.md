---
name: xlsx
description: >
  Create, analyze, audit, and edit spreadsheets (.xlsx, .csv, .tsv) with dynamic Excel formulas,
  clean financial/data formatting, summary tables, charts, and openpyxl/pandas workflows.
  USE FOR: building Excel workbooks, financial models, budgets, trackers, CSV/XLSX analysis,
  or fixing spreadsheet formulas.
license: Apache-2.0
allowed-tools: generate_excel_file export_document read_file
metadata:
  category: document
  source: anthropics/skills
  tags: xlsx,excel,spreadsheets,openpyxl,csv,formulas
---

# Spreadsheet (`.xlsx` / `.csv`) Skill

Build clean, dynamic, error-free spreadsheets where calculations stay live and auditable.

## Core Spreadsheet Rules
1. **Dynamic Formulas — Never Hardcode Computed Values:**
   - Always write real Excel formulas (`=SUM(B2:B13)`, `=AVERAGE(...)`, `=IFERROR(C2/B2, 0)`, `=INDEX/MATCH`, `=SUMIFS(...)`) instead of pre-calculating totals in Python and writing static numbers.
   - Keep raw inputs/assumptions in clearly separated input cells (e.g., light blue font or Assumptions block) so changing one assumption recalculates the entire model cleanly.
2. **Clean Visual & Number Formatting:**
   - Apply explicit Excel number formats (`$#,##0`, `0.0%`, `#,##0`, `yyyy-mm-dd`) instead of raw floats.
   - Style header rows cleanly (bold, subtle fill, bottom border, frozen top row `ws.freeze_panes = "A2"`), add AutoFilter on data tables, and auto-fit column widths with padding so zero `###` truncation occurs.
3. **Zero Formula Errors:**
   - Guard denominators with `IFERROR` / `IF(denom=0, 0, ...)`, double-check cell coordinates (`A1`, relative vs. `$A$1` absolute refs), and verify zero `#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, or circular reference errors.
4. **Data Analysis (`.csv` / `.xlsx`):**
   - Inspect schemas, missing values, duplicates, and types first with `pandas` or `openpyxl`, then summarize findings clearly alongside exact formulas or cleaned export tabs.
