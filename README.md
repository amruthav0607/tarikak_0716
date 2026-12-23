# TARIKA – ASCII Portrait Reveal

A cinematic 4-stage text-to-face animation and high-resolution typographic portrait built exclusively from thousands of repetitions of the name **`TARIKA`**, derived solely from the reference photograph in `assets/source_portrait.png`.

No random ASCII symbols and no background photograph overlay are used — every lit pixel in the final frame lies strictly inside a monospaced `T`, `A`, `R`, `I`, `K`, or `A` character against pure `#000000` black.

## Project Structure

```
tarika-ascii-portrait/
├── assets/
│   └── source_portrait.png       # Reference source photograph (sole source)
├── src/
│   ├── config.py                 # Resolution, font, preprocessing & timeline settings
│   ├── image_processor.py        # OpenCV grayscale, gentle contrast & proportion mapping
│   ├── typography.py             # Monospace glyph atlas & repeating TARIKA span layout
│   ├── portrait_renderer.py      # 1080p, tight 1x, 2x high-res & detail crop PNG builder
│   ├── animation_engine.py       # 4-stage Bezier word-ribbon animation engine
│   └── video_exporter.py         # H.264 MP4 exporter (imageio-ffmpeg) & storyboard sheet
├── output/                       # Generated PNG renders, storyboard & MP4 video
├── web/
│   └── index.html                # Pure-black local preview gallery page
├── main.py                       # Interactive real-time Pygame player
├── render_outputs.py             # Headless CLI generator for PNGs + 60fps Full HD MP4
├── serve.py                      # Local HTTP Range server for MP4 preview & downloads
└── requirements.txt
```

## Animation Stages (16.0s @ 60 fps)

1. **Stage 1 – Empty Screen (0.0s – 2.2s):** Pure black darkness; a handful of tiny white characters gradually awaken letter by letter into floating `TARIKA` words.
2. **Stage 2 – Characters Appearing (2.2s – 7.4s):** Thousands of upright `TARIKA` words emerge from across the black screen and sweep inward along smooth curved Bezier paths.
3. **Stage 3 – Face Formation (7.4s – 11.8s):** Words lock in gently from the outer silhouette and hair toward the cheeks, jawline, earrings, and finally the eyes, eyebrows, bindi, nose, and smile.
4. **Stage 4 – Final Reveal (11.8s – 16.0s):** All 23,688 characters (~3,948 repetitions of `TARIKA`) hold crisp and flicker-free in their final monospaced positions.

## Running

Install dependencies (if needed):

```powershell
pip install -r requirements.txt
```

### Interactive Pygame Player

```powershell
python main.py
```

Controls: `Space` Pause/Resume · `R` Replay · `1`–`4` Jump to stage · `S` Final reveal · `F` Fullscreen · `Esc`/`Q` Quit.

### Regenerate High-Resolution PNGs & MP4 Video

```powershell
python render_outputs.py
```

Optional flags: `--image <path>`, `--out-dir <path>`, `--fps 60`, `--crf 16`, `--static-only`, `--no-storyboard`.
