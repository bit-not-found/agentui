---
name: algorithmic-art
description: >
  Create generative, procedural, and algorithmic visual art using p5.js or HTML5 Canvas with
  seeded randomness, flow fields, fractals, particle systems, and interactive parameter controls.
  USE FOR: generative art, creative coding, p5.js sketches, procedural visuals, audio/math art.
license: Apache-2.0
metadata:
  category: design
  source: anthropics/skills
  tags: generative-art,p5js,canvas,creative-coding,math
---

# Algorithmic & Generative Art Skill

Create bespoke, mathematically grounded generative art as interactive, self-contained HTML/Canvas/p5.js experiences.

## Step 1: Define an Algorithmic Philosophy First
Before coding, articulate the underlying mathematical/natural system driving the piece:
- Examples: curl-noise vector flow fields, reaction-diffusion lattices, differential growth curves, recursive L-systems, orbital attractors, harmonic interference rings, or Voronoi subdivision.
- Choose a deliberate, restrained color palette (3–5 curated tones + deep canvas ground) rather than chaotic random RGB noise.

## Step 2: Build Seeded, Reproducible, Interactive Artwork
- **Seeded PRNG:** Always drive randomness from an explicit user-editable `seed` (e.g., Mulberry32 or `randomSeed(seed)` + `noiseSeed(seed)`) so favorite compositions can be reproduced, shared, and stepped (`Prev Seed` / `Next Seed` / `Randomize`).
- **Focused Parameter Controls:** Expose 4–6 meaningful live sliders (e.g., particle count, noise scale, turbulence, stroke weight, decay/trail alpha) in a minimal floating/side control panel plus `Pause/Resume`, `Reset`, and `Export PNG` (`canvas.toDataURL('image/png')`).
- **Performance & Craft:** Use crisp HiDPI (`devicePixelRatio`) scaling, smooth `requestAnimationFrame` loops, and layered translucent strokes so organic depth emerges over time without bogging down CPU/browser frame rates.
