# TARIKA – Full-Colour Eyes Closed-to-Open ASCII Reveal

A full-screen (`1920×1080`, 60 fps), **full-colour** typographic animation built exclusively from thousands of repetitions of the name **`TARIKA`**, derived solely from `assets/source_portrait.png`.

- **Default mode (`eyes`):** Focuses exclusively on her **two eyes, eyebrows, bindi, and upper half of her nose**—no mouth, lips, cheeks, chin, or earrings—scaled proportionally to fill the full 16:9 screen. Thousands of naturally coloured `TARIKA` letters gather into her **closed eyes**, then the eyelids smoothly open to reveal her actual eyes.
- **Preserved mode (`full`):** The original full-face grayscale ASCII portrait remains intact via `--mode full`.

No random ASCII symbols and no background photograph overlay are used—every lit pixel lies strictly inside a monospaced `T`, `A`, `R`, `I`, `K`, or `A` glyph against pure `#000000` black.

## Project Structure

```
tarika-ascii-portrait/
├── assets/
│   └── source_portrait.png       # Reference source photograph (sole source)
├── src/
│   ├── config.py                 # Mode, grid, typography & timeline settings
│   ├── image_processor.py        # Full-face grayscale preprocessing (mode="full")
│   ├── eye_animation.py          # Anatomical eyes+brows+upper-nose crop, colour & eyelid rig
│   ├── typography.py             # Monospace glyph atlas & repeating TARIKA span layout
│   ├── portrait_renderer.py      # Full-face static PNG renderer (mode="full")
│   ├── animation_engine.py       # Full-colour eyes engine + preserved full-face engine
│   └── video_exporter.py         # H.264 MP4 exporter (imageio-ffmpeg) & storyboard sheet
├── output/                       # Rendered PNGs, storyboard & 1080p 60fps MP4
├── web/
│   └── index.html                # Full-screen pure-black web gallery & player
├── main.py                       # Interactive full-screen Pygame player
├── render_outputs.py             # Headless CLI generator (eyes default, --mode full preserved)
├── serve.py                      # Local HTTP Range server for smooth MP4 streaming
└── requirements.txt
```

## Animation Sequence (`eyes` mode, 16.0s @ 60 fps)

1. **Stage 1 – Awakening (0.0s – 1.7s):** Pure black canvas; a few tiny coloured `TARIKA` characters awaken letter-by-letter.
2. **Stage 2 – Gathering Closed Eyes (1.7s – 6.4s):** Thousands of full-colour `TARIKA` words stream across the full 1920×1080 screen along smooth curved Bezier paths to form her closed eyes, eyebrows, bindi, and upper nose.
3. **Stage 3 – Eyes Closed (6.4s – 8.2s):** Peaceful closed-eyes hold constructed 100% from coloured `TARIKA` text.
4. **Stage 4 – Eyes Opening (8.2s – 11.8s):** Smooth, natural eyelid opening strictly through the fixed monospaced `TARIKA` letter grid, revealing her original eyes, iris, pupils, catchlights, and eyelashes.
5. **Stage 5 – Eyes Open Reveal (11.8s – 16.0s):** Full-screen hold with both eyes open in full natural colour.

## Running

```powershell
# Interactive full-screen Pygame viewer (default: eyes mode)
python main.py
python main.py --windowed       # Windowed mode
python main.py --mode full      # Original full-face grayscale mode

# Regenerate outputs & 1080p 60fps MP4
python render_outputs.py
python render_outputs.py --mode full

# Local web player
python serve.py 8765            # Open http://localhost:8765/
```

Pygame controls: `Space` Pause/Resume · `R` Replay · `1`–`5` Jump to stage · `S` Final reveal · `F` Fullscreen toggle · `Esc`/`Q` Quit.
