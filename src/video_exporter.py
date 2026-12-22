"""High-quality H.264 MP4 video exporter supporting both full-colour RGB and grayscale engines."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Protocol

import cv2
import imageio_ffmpeg
import numpy as np

from .config import PortraitConfig


class AnimationEngineProtocol(Protocol):
    def reset(self) -> None: ...
    def render_frame(self, t: float) -> np.ndarray: ...
    def get_stage_label(self, t: float) -> str: ...


def _to_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert either grayscale (H, W) or RGB (H, W, 3) frame cleanly to BGR."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def export_animation_video(
    engine: AnimationEngineProtocol,
    cfg: PortraitConfig,
    output_path: Path | None = None,
    crf: int = 18,
    preset: str = "medium",
) -> Path:
    """Render every frame at cfg.fps and encode a crisp Full HD H.264 MP4."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = output_path or (cfg.output_dir / "tarika_reveal.mp4")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    total_frames = int(round(cfg.duration * cfg.fps))
    hold_start = cfg.eyes_open_end if cfg.mode == "eyes" else cfg.stage3_end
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
        f"{cfg.duration:.1f}s, mode={cfg.mode}) -> {mp4_path}"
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
            if ts >= hold_start and cached_final_bgr is not None:
                proc.stdin.write(cached_final_bgr)
            else:
                frame = engine.render_frame(ts)
                raw = _to_bgr(frame).tobytes()
                if ts >= hold_start:
                    cached_final_bgr = raw
                proc.stdin.write(raw)

            if (idx + 1) % 60 == 0 or idx + 1 == total_frames:
                elapsed = time.perf_counter() - t0
                pct = 100.0 * (idx + 1) / total_frames
                label = engine.get_stage_label(ts).replace("–", "-")
                print(
                    f"  Frame {idx + 1:4d}/{total_frames} ({pct:5.1f}%) | "
                    f"t={ts:5.2f}s | {label} | {elapsed:5.1f}s elapsed",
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
    engine: AnimationEngineProtocol,
    cfg: PortraitConfig,
    timestamps: tuple[float, ...] | None = None,
    output_path: Path | None = None,
) -> Path:
    """Create a 4x2 visual storyboard sheet verifying every animation stage."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_path or (cfg.output_dir / "storyboard_preview.png")

    if timestamps is None:
        if cfg.mode == "eyes":
            timestamps = (1.0, 2.8, 4.6, 7.2, 9.2, 10.0, 10.9, 14.0)
        else:
            timestamps = (1.0, 2.0, 3.6, 5.6, 7.6, 9.2, 10.6, 13.5)

    thumb_w, thumb_h = 640, 360
    grid = np.zeros((thumb_h * 2 + 12, thumb_w * 4 + 12, 3), dtype=np.uint8)
    engine.reset()

    for i, ts in enumerate(timestamps[:8]):
        bgr_full = _to_bgr(engine.render_frame(ts))
        small = cv2.resize(bgr_full, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(small, (0, 0), (thumb_w - 1, thumb_h - 1), (42, 42, 42), 1)
        stage_ascii = engine.get_stage_label(ts).replace("–", "-")
        label = f"t={ts:.1f}s  {stage_ascii}"
        cv2.putText(
            small, label, (14, thumb_h - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 205, 205), 1, cv2.LINE_AA
        )
        r, c = divmod(i, 4)
        y0 = r * (thumb_h + 12)
        x0 = c * (thumb_w + 4)
        grid[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = small

    cv2.imwrite(str(out_path), grid)
    return out_path
