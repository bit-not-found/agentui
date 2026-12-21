---
name: pdf
description: >
  Read, extract text and tables from, create, merge, split, fill forms in, and annotate PDF
  documents using pypdf, pdfplumber, ReportLab, or WeasyPrint. USE FOR: parsing PDFs, extracting
  tables/data from PDF files, generating clean PDF reports, merging/splitting PDFs, or filling
  PDF forms.
license: Apache-2.0
allowed-tools: generate_pdf_doc export_document read_file
metadata:
  category: document
  source: anthropics/skills
  tags: pdf,pypdf,pdfplumber,reportlab,documents
---

# PDF Processing & Generation Skill

Handle PDF reading, extraction, manipulation, and publication-grade PDF generation reliably.

## Choosing the Right Tool for the Task
- **Reading & Table Extraction:**
  - Use `pdfplumber` for structured tables, bounding boxes, and layout-preserving text extraction.
  - Use `pypdf` for fast plain text, metadata, bookmarks, merging, splitting, rotating, and encryption/decryption.
  - For scanned/image-only PDFs where text extraction returns empty, note that OCR (`pytesseract` + `pdf2image` / `pdftoppm`) is required before extracting text.
- **Generating Clean New PDFs:**
  - Prefer **HTML/CSS → PDF** (WeasyPrint or headless Chromium print) for modern reports, invoices, and multi-column layouts using `@page` margins, running headers/footers, and `break-inside: avoid`.
  - Use **ReportLab** (`SimpleDocTemplate` + `ParagraphStyle` + `TableStyle`) when pure-Python programmatic drawing or exact coordinate placement is needed.
- **Filling Forms & Annotations:**
  - Inspect AcroForm field names first via `PdfReader(path).get_fields()` before filling with `PdfWriter.update_page_form_field_values(...)`.

## Quality Checks
- Never clip text at page edges; keep explicit page margins (`>= 0.65 in`) and repeat table headers across page breaks.
- After generating or merging a PDF, verify page count and inspect extracted text (or render page thumbnails via `pdftoppm`) to confirm layout integrity.
