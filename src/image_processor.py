"""Image preprocessing module that preserves facial identity and proportions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PortraitConfig


@dataclass
class ProcessedPortrait:
    """Preprocessed grayscale luminance maps and exact grid geometry."""

    source_bgr: np.ndarray
    source_w: int
    source_h: int
    cols: int
    rows: int
    portrait_w: int
    portrait_h: int
    offset_x: int
    offset_y: int
    luminance_px: np.ndarray      # float32 (portrait_h, portrait_w) in [0, 255]
    luminance_cell: np.ndarray    # float32 (rows, cols) average brightness per cell


def compute_grid_geometry(
    src_w: int, src_h: int, cfg: PortraitConfig
) -> tuple[int, int, int, int, int, int]:
    """Compute grid cols/rows and centered pixel placement preserving exact aspect ratio."""
    rows = max(1, cfg.portrait_target_h // cfg.cell_h)
    portrait_h = rows * cfg.cell_h
    exact_w = portrait_h * (src_w / src_h)
    cols = max(1, int(round(exact_w / cfg.cell_w)))
    portrait_w = cols * cfg.cell_w
    offset_x = (cfg.canvas_w - portrait_w) // 2
    offset_y = (cfg.canvas_h - portrait_h) // 2
    return cols, rows, portrait_w, portrait_h, offset_x, offset_y


def _preprocess_luminance(
    bgr: np.ndarray, out_w: int, out_h: int, cfg: PortraitConfig
) -> np.ndarray:
    """Convert BGR portrait to high-clarity grayscale luminance without altering identity."""
    interp = cv2.INTER_CUBIC if out_w >= bgr.shape[1] else cv2.INTER_AREA
    resized = cv2.resize(bgr, (out_w, out_h), interpolation=interp)

    # Standard BT.601 luminance gives crisp lip-vs-teeth separation and authentic skin tones
    b = resized[:, :, 0].astype(np.float32)
    g = resized[:, :, 1].astype(np.float32)
    r = resized[:, :, 2].astype(np.float32)
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    # Subtle local contrast enhancement (keeps eyes, brows, bindi, and hair crisp)
    if cfg.clahe_blend > 0.0:
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=(6, 6))
        gray_u8 = np.clip(gray, 0.0, 255.0).astype(np.uint8)
        enhanced = clahe.apply(gray_u8).astype(np.float32)
        gray = (1.0 - cfg.clahe_blend) * gray + cfg.clahe_blend * enhanced

    # Mild unsharp mask proportional to output resolution (no invented features)
    if cfg.unsharp_amount > 0.0:
        sigma = max(1.0, out_w / 180.0)
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        gray = gray + cfg.unsharp_amount * (gray - blurred)

    lo, hi = np.percentile(gray, (cfg.contrast_low_pct, cfg.contrast_high_pct))
    norm = np.clip((gray - lo) / max(hi - lo, 1.0), 0.0, 1.0)

    # Blend linear with smoothstep S-curve to deepen pupils/hair while keeping midtones rich
    s_curve = norm * norm * (3.0 - 2.0 * norm)
    norm = (1.0 - cfg.s_curve_blend) * norm + cfg.s_curve_blend * s_curve
    norm = np.power(np.clip(norm, 0.0, 1.0), cfg.gamma)

    # Gentle radial edge falloff so out-of-focus corners merge naturally into pure black
    if cfg.corner_soften > 0.0:
        yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
        ny = (yy / float(out_h) - 0.53) / 0.55
        nx = (xx / float(out_w) - 0.50) / 0.58
        dist = np.sqrt(nx * nx + ny * ny)
        falloff = np.clip((dist - 0.55) / 0.65, 0.0, 1.0) ** 1.4
        vig = 1.0 - cfg.corner_soften * falloff
        norm = norm * vig

    floor = cfg.min_luminance_floor
    return floor + norm * (255.0 - floor)


def load_and_process_portrait(
    cfg: PortraitConfig, image_path: Path | None = None
) -> ProcessedPortrait:
    """Load the sole source photograph and prepare luminance maps for typography."""
    path = Path(image_path) if image_path is not None else cfg.source_image
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read source portrait image: {path}")

    src_h, src_w = bgr.shape[:2]
    cols, rows, portrait_w, portrait_h, offset_x, offset_y = compute_grid_geometry(
        src_w, src_h, cfg
    )

    lum_px = _preprocess_luminance(bgr, portrait_w, portrait_h, cfg)
    lum_cell = lum_px.reshape(rows, cfg.cell_h, cols, cfg.cell_w).mean(axis=(1, 3))

    return ProcessedPortrait(
        source_bgr=bgr,
        source_w=src_w,
        source_h=src_h,
        cols=cols,
        rows=rows,
        portrait_w=portrait_w,
        portrait_h=portrait_h,
        offset_x=offset_x,
        offset_y=offset_y,
        luminance_px=lum_px,
        luminance_cell=lum_cell,
    )


def compute_luminance_at_scale(
    portrait: ProcessedPortrait, cfg: PortraitConfig, scale: int
) -> np.ndarray:
    """Generate a crisp scaled luminance map matching the high-res glyph grid."""
    if scale == 1:
        return portrait.luminance_px
    return _preprocess_luminance(
        portrait.source_bgr,
        portrait.portrait_w * scale,
        portrait.portrait_h * scale,
        cfg,
    )
