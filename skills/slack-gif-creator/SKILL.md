---
name: slack-gif-creator
description: >
  Design and build crisp, lightweight, looping animated GIFs optimized for Slack, Discord, and
  chat reactions using Python (Pillow/imageio) or HTML Canvas frame capture. USE FOR: creating
  animated GIFs, custom Slack emoji GIFs, motion stickers, or looping status animations.
license: Apache-2.0
metadata:
  category: design
  source: anthropics/skills
  tags: gif,animation,slack,pillow,motion
---

# Slack & Chat GIF Creator Skill

Create punchy, readable, lightweight looping GIF animations tailored to chat constraints.

## Technical Constraints (Chat-Safe Defaults)
- **Custom Emoji Size:** `128x128` px, strictly **< 128 KB** (Slack emoji limit), `10–15 fps`, `12–24` frames.
- **Inline Message / Reaction GIF:** `320x320` or `480x270` px, target **< 1.5 MB**, `12–20 fps`, `24–48` frames.
- **Seamless Loop:** Ensure frame `N` eases smoothly back into frame `0` (use periodic `sin`/`cos` easing or symmetric bounce curves) so loops never visibly snap.

## Animation & Craft Workflow
1. **Bold Readability at Small Sizes:** Use thick outlines (`2–4 px`), high-contrast colors, and oversized shapes/text so the animation reads instantly even at `32x32` px in a chat reaction bar.
2. **Smooth Motion Principles:** Apply ease-in-out cubic/sine curves, subtle squash-and-stretch, anticipation, or staggered pop-in rather than rigid linear movement.
3. **Palette & Size Optimization (Python + Pillow):**
   - Render frames in RGBA/RGB with anti-aliasing (`2x` supersampling then `Image.LANCZOS` downscale for crisp edges).
   - Quantize to an adaptive palette (`64–128` colors), save with `optimize=True`, `loop=0`, `disposal=2` (for transparency), and report final file size + dimensions.
