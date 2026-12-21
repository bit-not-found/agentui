---
name: internal-comms
description: >
  Write clear, structured internal workplace communications including 3P updates (Progress, Plans,
  Problems), status reports, leadership updates, incident summaries, project announcements, and
  internal FAQs. USE FOR: status updates, newsletters, team announcements, incident comms, FAQs.
license: Apache-2.0
metadata:
  category: writing
  source: anthropics/skills
  tags: comms,status-report,leadership,faq,incident
---

# Internal Communications Skill

Produce crisp, scannable, low-friction internal updates tailored to busy teams and leadership.

## Step 1: Select the Right Format
Match the communication goal to a proven template:
- **3P Update (Progress / Plans / Problems):** Weekly team or project cadence.
  - *Progress:* 3–5 concrete shipped outcomes (impact, not just busywork).
  - *Plans:* Top 3 priorities for next period with owners/dates.
  - *Problems / Risks:* Blockers, help needed, and mitigation owner.
- **Leadership / Executive Update:** Start with a 2-sentence **TL;DR & Status Pill** (`On Track` / `At Risk` / `Blocked`), followed by Key Metrics, Decisions Needed (explicit owner + deadline), and Next Milestones.
- **Incident / Outage Summary:** Current Status, Customer Impact, Timeline (UTC), Root Cause (confirmed vs. investigating), Mitigation / Next Update Time.
- **Internal FAQ / Launch Announcement:** What is changing, Why now, Who is impacted, Effective date, Action required, and 4–6 direct Q&As.

## Step 2: Enforce Crisp Communication Standards
- **Lead with the takeaway:** Put status, decisions needed, and action items in the first 3 lines.
- **Be specific and honest:** Flag risks early with concrete mitigation steps; never bury bad news at the bottom.
- **Scannable formatting:** Short bullets (1–2 lines each), bold lead-ins, clean Markdown tables for milestones/metrics, zero corporate jargon or fluff.
- **Never fabricate metrics or dates:** Use clear placeholders (`[XX%]`, `[Date]`, `[Owner]`) when the user hasn't supplied exact figures.
