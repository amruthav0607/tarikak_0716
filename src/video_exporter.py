"""High-quality H.264 MP4 video exporter using imageio_ffmpeg + storyboard generator."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .animation_engine import TarikaAnimationEngine
from .config import PortraitConfig


def export_animation_video(
    engine: TarikaAnimationEngine,
    cfg: PortraitConfig,
    output_path: Path | None = None,
    crf: int = 16,
    preset: str = "medium",
) -> Path:
    """Render every frame at cfg.fps and encode a crisp Full HD H.264 MP4."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path or (cfg.output_dir / "tarika_reveal.mp4")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    total_frames = int(round(cfg.duration * cfg.fps))
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{cfg.canvas_w}x{cfg.canvas_h}",
        "-r", str(cfg.fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-movflags", "+faststart",
        str(mp4_path),
    ]

    print(
        f"Rendering {total_frames} frames ({cfg.canvas_w}x{cfg.canvas_h} @ {cfg.fps} fps, "
        f"{cfg.duration:.1f}s) -> {mp4_path}"
    )
    engine.reset()
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    try:
        cached_final_bgr: bytes | None = None
        for idx in range(total_frames):
            ts = idx / float(cfg.fps)
            if ts >= cfg.stage3_end and cached_final_bgr is not None:
                proc.stdin.write(cached_final_bgr)
            else:
                gray = engine.render_frame(ts)
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                raw = bgr.tobytes()
                if ts >= cfg.stage3_end:
                    cached_final_bgr = raw
                proc.stdin.write(raw)

            if (idx + 1) % 60 == 0 or idx + 1 == total_frames:
                elapsed = time.perf_counter() - t0
                pct = 100.0 * (idx + 1) / total_frames
                print(
                    f"  Frame {idx + 1:4d}/{total_frames} ({pct:5.1f}%) | "
                    f"t={ts:5.2f}s | {engine.get_stage_label(ts)} | {elapsed:5.1f}s elapsed",
                    flush=True,
                )
    finally:
        proc.stdin.close()

    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}:\n{stderr_out}")

    total_sec = time.perf_counter() - t0
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"Video export complete in {total_sec:.1f}s ({size_mb:.2f} MB): {mp4_path}")
    return mp4_path


def save_storyboard_preview(
    engine: TarikaAnimationEngine,
    cfg: PortraitConfig,
    timestamps: tuple[float, ...] = (1.0, 2.0, 3.6, 5.6, 7.6, 9.2, 10.6, 13.5),
    output_path: Path | None = None,
) -> Path:
    """Create a 4x2 visual storyboard sheet verifying every animation stage."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_path or (cfg.output_dir / "storyboard_preview.png")

    thumb_w, thumb_h = 640, 360
    grid = np.zeros((thumb_h * 2 + 12, thumb_w * 4 + 12, 3), dtype=np.uint8)
    engine.reset()

    for i, ts in enumerate(timestamps[:8]):
        gray = engine.render_frame(ts)
        small = cv2.resize(gray, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        # Subtle corner frame border & ASCII-safe timestamp label on storyboard only
        cv2.rectangle(bgr, (0, 0), (thumb_w - 1, thumb_h - 1), (42, 42, 42), 1)
        stage_ascii = engine.get_stage_label(ts).replace("–", "-")
        label = f"t={ts:.1f}s  {stage_ascii}"
        cv2.putText(
            bgr, label, (14, thumb_h - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 190, 190), 1, cv2.LINE_AA
        )
        r, c = divmod(i, 4)
        y0 = r * (thumb_h + 12)
        x0 = c * (thumb_w + 4)
        grid[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = bgr

    cv2.imwrite(str(out_path), grid)
    return out_path
