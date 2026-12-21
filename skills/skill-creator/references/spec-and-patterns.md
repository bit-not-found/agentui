# Agent Skills Specification & Authoring Patterns

## Folder Layout (Progressive Disclosure)
```text
skills/<skill-name>/
├── SKILL.md          # Required: YAML frontmatter + concise imperative workflow (<500 lines)
├── references/       # Optional: Deep docs, checklists, schemas loaded on demand
├── scripts/          # Optional: Deterministic helper scripts
└── assets/           # Optional: Output templates, styles, snippets
```

## Progressive Disclosure Layers
1. **Discovery Index (~50–80 tokens/skill):** Only `name` and compact trigger metadata stay in startup context.
2. **Skill Body (`load_skill` or slash/auto-match):** Full `SKILL.md` instructions load only when the task matches.
3. **Deep Resources (`read_skill_resource`):** Reference files load only when the workflow specifically requires them.

## Writing Strong Trigger Descriptions
- **Weak:** `"Helps with documents and writing."` (too vague — triggers randomly or never).
- **Strong:** `"Structured 3-stage workflow for co-authoring technical specs, PRDs, RFCs, and proposals. USE FOR: drafting design docs, structuring proposals, refining decision documents. DO NOT USE FOR: quick emails or bug fixes."`

## Quality Checklist Before Saving
- [ ] `name` is kebab-case (`a-z`, `0-9`, `-`), <= 64 characters.
- [ ] `description` clearly states BOTH capability AND trigger conditions (<= 1024 chars).
- [ ] Instructions use imperative verbs, concrete steps, and explicit anti-patterns.
- [ ] `SKILL.md` stays concise (< 500 lines; ideal < 200 lines for local models).
- [ ] No hardcoded secrets, unsafe paths, or instructions that conflict with safety/grounding rules.
