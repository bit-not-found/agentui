---
name: webapp-testing
description: >
  Systematic methodology for testing, debugging, and verifying local web applications using
  Playwright, browser reconnaissance, DOM inspection, console/network diagnostics, and resilient
  end-to-end tests. USE FOR: testing web apps, writing Playwright tests, debugging frontend bugs,
  verifying UI flows, and inspecting rendered DOM or network errors.
license: Apache-2.0
metadata:
  category: developer
  source: anthropics/skills
  tags: playwright,testing,e2e,debugging,web
---

# Web Application Testing Skill

Follow a disciplined **Reconnaissance → Action → Verification** workflow when testing or debugging web applications.

## Phase 1: Reconnaissance First (Never Guess Selectors)
1. **Confirm the server is running** on the expected host/port before launching browser tests; keep startup/teardown deterministic so no orphan server processes remain.
2. **Wait for true readiness:** Wait for `networkidle` (or a visible key landmark element) on SPAs/client-rendered apps before inspecting the DOM.
3. **Capture full state upfront:** Record console errors (`page.on('console')`), uncaught `pageerror` exceptions, failed network requests (`status >= 400`), visible buttons/links/inputs, and a screenshot when diagnosing layout issues.

## Phase 2: Resilient Selectors & Realistic Interactions
- Prefer user-facing accessible locators in strict priority order:
  1. `getByRole('button', { name: ... })` / `getByLabel(...)`
  2. `getByPlaceholder(...)` / `getByText(...)`
  3. Stable `data-testid` attributes (avoid brittle deep CSS/XPath chains or generated utility classes).
- Rely on Playwright auto-waiting assertions (`await expect(locator).toBeVisible()`, `toHaveText()`, `toHaveURL()`) — never scatter arbitrary `waitForTimeout(3000)` sleeps.

## Phase 3: High-Signal Test Coverage
Verify each critical flow end-to-end:
- Happy path + persistence across page reload
- Validation/error states & network failure resilience
- Keyboard navigation (`Tab`, `Enter`, `Escape` on dialogs/menus) and responsive mobile viewport layout
- Zero uncaught `console.error` or `pageerror` events during the flow.
